import argparse
import logging
import os
import time
import gym
import numpy as np
import torch
from space import Space
from ddpg import DDPG
from wrappers import NormalizedActions
from client import Client, DEFAULT_PORT
from ping_pong_env import PingPongEnv
# Create logger
logger = logging.getLogger('test')
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())

# Libdom raises an error if this is not set to true on Mac OSX
# see https://github.com/openai/spinningup/issues/16 for more information
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# Parse given arguments
parser = argparse.ArgumentParser()
parser.add_argument('--client_name', default='TEST_AI', type=str)
parser.add_argument('--client_port', default=DEFAULT_PORT, type=int)
parser.add_argument('--client_host', default='localhost', type=str)
parser.add_argument('--env', default='PingPongenv', type=str)
parser.add_argument("--save_dir", default="./models/", help="Dir. path to load a model")
parser.add_argument("--episodes", default=240000, help="Num. of test episodes")
args = parser.parse_args()


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# Some parameters, which are not saved in the network files
gamma = 0.99  # discount factor for reward (default: 0.99)
tau = 0.001  # discount factor for model (default: 0.001)
hidden_size = (400, 300)  # size of the hidden layers (Deepmind: 400 and 300; OpenAI: 64)

if __name__ == "__main__":

    logger.info("Using device: {}".format(device))
    

    checkpoint_dir = args.save_dir + args.env
    space = Space()
    agent = DDPG(gamma,
                 tau,
                 hidden_size,
                 space.observation_space.shape[0],
                 space.action_space,
                 checkpoint_dir=checkpoint_dir
                 )

    
    agent.load_checkpoint()
    agent.set_eval()
    time.sleep(3)
    
    
    # Load the agents parameters
    
    
    cli = Client(args.client_name, args.client_host, args.client_port)
    env = PingPongEnv(cli)
    num_auto_action = 2

    for _ in range(args.episodes):
        step = 0
        returns = list()
        state = torch.Tensor([env.reset()]).to(device)
        episode_return = 0
        while True:
            

            action = agent.calc_action(state, action_noise=None)
            q_value = agent.critic(state, action)
            next_state, reward, done, action_done,_, _ = env.step(action.cpu().numpy()[0],num_auto_action)
            episode_return += reward

            state = torch.Tensor([next_state]).to(device)

            step += 1

            if done:
                #logger.info(episode_return)
                returns.append(episode_return)
                break

    mean = np.mean(returns)
    variance = np.var(returns)
    # logger.info("Score (on 100 episodes): {} +/- {}".format(mean, variance))
