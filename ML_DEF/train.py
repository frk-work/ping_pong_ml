import argparse
import logging
import os
import random
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from ping_pong_env import PingPongEnv, DT
from space import Space
from ddpg import DDPG
from utils.noise import OrnsteinUhlenbeckActionNoise
from utils.replay_memory import ReplayMemory, Transition
from client import Client, DEFAULT_PORT

def ball_is_close(state):
    # Estrai le informazioni necessarie dallo stato
    px, py, pz = state[11:14]
    bx, by, bz = state[17:20]
    vx, vy, vz = state[20:23]
    dist = np.linalg.norm([px - bx, py - by, pz - bz])
    vel = np.linalg.norm([vx, vy, vz])
    return dist < vel * 4.0 * DT

# Imposta i parametri tramite argparse
parser = argparse.ArgumentParser()
parser.add_argument('--client_name', default='AI', type=str)
parser.add_argument('--client_port', default=DEFAULT_PORT, type=int)
parser.add_argument('--env', default='PingPongenv', type=str)
parser.add_argument('--gamma', default=0.99, type=float)
parser.add_argument('--tau', default=0.005, type=float)
parser.add_argument('--hidden_size', default=[400, 300], type=int, nargs='+')
parser.add_argument('--replay_size', default=1e6, type=int)
parser.add_argument('--batch_size', default=64, type=int)
parser.add_argument('--noise_stddev', default=10, type=float)
parser.add_argument('--timesteps', default=240000, type=int)
parser.add_argument('--n_test_cycles', default=10, type=int)
parser.add_argument('--save_dir', default='./models/', type=str)
parser.add_argument('--load_model', action='store_true')
parser.add_argument('--reward_threshold', default=200, type=int)
args = parser.parse_args()

# Definisci il logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if __name__ == "__main__":

    checkpoint_dir = args.save_dir + args.env
    writer = SummaryWriter('runs/run_1')

    # Inizializza il client e il device
    space = Space()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_auto_action = 10  
    state_queue_size = 1  

    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    

    # Definisci e costruisci l'agente DDPG
    hidden_size = tuple(args.hidden_size)
    agent = DDPG(args.gamma,
                 args.tau,
                 hidden_size,
                 space.observation_space.shape[0],  # Corrected attribute name
                 space.action_space,
                 checkpoint_dir=checkpoint_dir
                 )

    # Inizializza la memoria di replay
    memory = ReplayMemory(int(args.replay_size))

    # Inizializza OU-Noise
    nb_actions = space.action_space.shape[-1]
    ou_noise = OrnsteinUhlenbeckActionNoise(mu=np.zeros(nb_actions),
                                            sigma=float(args.noise_stddev) * np.ones(nb_actions))


    # Define counters and other variables
    start_step = 0
    # timestep = start_step
    # if args.load_model:
        # Load agent if necessary
    start_step, memory = agent.load_checkpoint()
    agent.set_train()
    time.sleep(2)


    cli = Client(args.client_name, host='localhost', port=DEFAULT_PORT)
    # Inizializza l'ambiente
    env = PingPongEnv(cli)

    
    timestep = start_step // 24000 + 1   
    rewards, policy_losses, value_losses, mean_test_rewards = [], [], [], []
    epoch = 0
    t = 0
    time_last_checkpoint = time.time()

    # Coda per memorizzare gli ultimi quattro stati
    state_queue = []

    # Inizia l'addestramento
    while timestep <= args.timesteps:
        ou_noise.reset()
        epoch_return = 0
        state = torch.Tensor(env.reset()).unsqueeze(0).to(device)
        state_queue.clear()  # Resetta la coda all'inizio di ogni episodio
        while True:

            action = agent.calc_action(state, ou_noise)
            
                
            
            if timestep % 10000 == 0:
                if num_auto_action > 3 and num_auto_action != 10:
                    num_auto_action -= 2
                elif num_auto_action == 3 or num_auto_action == 10:
                    num_auto_action -= 1
                if state_queue_size <5:
                    state_queue_size += 1

            if timestep % 20000 == 0:
                agent.save_checkpoint(timestep, memory)

            next_state, reward, done, action_done,_, _ = env.step(action.cpu().numpy()[0],num_auto_action)
            timestep += 1


            epoch_return += reward

            state_ball_close = next_state 
            current_reward = reward
            

            mask = torch.Tensor([done]).to(device)
            reward = torch.Tensor([reward]).to(device)
            next_state = torch.Tensor([next_state]).to(device)
            action_done = torch.Tensor([action_done]).to(device)
            # Aggiungi lo stato corrente alla coda
            if ball_is_close(state_ball_close):
                state_queue.append((state, action_done, mask, next_state, reward))
                if len(state_queue) > state_queue_size:
                    state_queue.pop(0)

            # Verifica se la pallina Ã¨ vicina alla racchetta
            if current_reward > 0.1 or current_reward < 0:
                for s, a, m, ns, r in state_queue:
                    memory.push(s, a, m, ns, r) 
                    
                current_reward = torch.Tensor([current_reward]).to(device)
                memory.push(state,action_done,mask,next_state,current_reward)
                
                
            state = next_state

            epoch_value_loss = 0
            epoch_policy_loss = 0

            if len(memory) > args.batch_size:
                transitions = memory.sample(args.batch_size)
                batch = Transition(*zip(*transitions))

                value_loss, policy_loss = agent.update_params(batch)

                epoch_value_loss += value_loss
                epoch_policy_loss += policy_loss

            if done:
                break

        rewards.append(epoch_return)
        value_losses.append(epoch_value_loss)
        policy_losses.append(epoch_policy_loss)
        writer.add_scalar('epoch/return', epoch_return, epoch)

        if timestep >= 24000 * t:  # prima era 8MILA
            t += 1
            test_rewards = []
            for _ in range(args.n_test_cycles):
                state = torch.Tensor([env.reset()]).to(device)
                test_reward = 0
                while True:

                    action = agent.calc_action(state)

                    next_state, reward, done,action_done, _, _ = env.step(action.cpu().numpy()[0],num_auto_action)
                    test_reward += reward

                    next_state = torch.Tensor([next_state]).to(device)

                    state = next_state
                    if done:
                        break
                test_rewards.append(test_reward)

            mean_test_rewards.append(np.mean(test_rewards))

            for name, param in agent.actor.named_parameters():
                writer.add_histogram(name, param.clone().cpu().data.numpy(), epoch)
            for name, param in agent.critic.named_parameters():
                writer.add_histogram(name, param.clone().cpu().data.numpy(), epoch)

            writer.add_scalar('test/mean_test_return', mean_test_rewards[-1], epoch)
            logger.info("Epoch: {}, current timestep: {}, last reward: {}, "
                        "mean reward: {}, mean test reward {}".format(epoch,
                                                                      timestep,
                                                                      rewards[-1],
                                                                      np.mean(rewards[-10:]),
                                                                      np.mean(test_rewards)))

            if np.mean(mean_test_rewards[-3:]) >= args.reward_threshold:
                agent.save_checkpoint(timestep, memory)
                time_last_checkpoint = time.time()
                logger.info('Saved model at {}'.format(time.strftime('%a, %d %b %Y %H:%M:%S GMT', time.localtime())))

        epoch += 1

    agent.save_checkpoint(timestep, memory)
    logger.info('Saved model at endtime {}'.format(time.strftime('%a, %d %b %Y %H:%M:%S GMT', time.localtime())))
    logger.info('Stopping training at {}'.format(time.strftime('%a, %d %b %Y %H:%M:%S GMT', time.localtime())))
    env.close()