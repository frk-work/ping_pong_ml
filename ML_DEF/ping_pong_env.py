import sys
import time
import numpy as np
import gym
from gym import spaces
from client import  JOINTS, STATE_DIMENSION


DT= 1.0/50
TABLE_LENGHT=2.4

def ball_is_close(state):
    # Estrai le informazioni necessarie dallo stato
    px, py, pz = state[11:14]
    bx, by, bz = state[17:20]
    vx, vy, vz = state[20:23]
    dist = np.linalg.norm([px - bx, py - by, pz - bz])
    vel = np.linalg.norm([vx, vy, vz])
    return dist < vel * 4.0 * DT

class PingPongEnv(gym.Env):
    def __init__(self, client):
        super(PingPongEnv, self).__init__()
        self.client = client
        self.auto = AutoPlayerInterface()
        self.previous_state = None
        self.current_state = None

    def step(self, action,num_auto_action):
        self.previous_state = self.client.get_state()
        
        if  ball_is_close(self.previous_state):
            auto_action = self.auto.update(self.previous_state)
            action[:num_auto_action] = auto_action[:num_auto_action]
            
        else:
            action = self.auto.update(self.previous_state)

        self.client.send_joints(action)
        time.sleep(0.1)  # 100 ms delay
        self.current_state = self.client.get_state()
        reward = self.calculate_reward(self.current_state, self.previous_state)
        done = self.current_state[28] == 0
        return self.current_state, reward, done, action, {}, {}

    def reset(self, seed=None, options=None):
        initial_state = np.zeros(STATE_DIMENSION+1)
        j = np.zeros((JOINTS,))
        j[2] = np.pi
        j[10] = np.pi / 2
        j[5] = np.pi / 2
        j[9] = np.pi / 4
        self.client.send_joints(j)
        return initial_state

    """ def calculate_reward(self, current_state, previous_state):
        reward = 0
        if not previous_state[31] and current_state[31]:
            reward += 0.1
        if current_state[32] and current_state[31] and not current_state[27] and not current_state[26] and previous_state[29]:
            reward += 5
        if not previous_state[33] and current_state[33]:
            reward += 15
        if not previous_state[30] and current_state[30]:
            reward -= 1
        if current_state[35] > previous_state[35]:
            reward -= 5
        if current_state[34] > previous_state[34]:
            reward += 25
        return reward  """
    def calculate_reward(self, current_state, previous_state):
        reward = 0
         # se colpisco la pallina (Non era Colpita - l'abbiamo Colpita)
        if not previous_state[31] and current_state[31]:
            reward += 0.1

        # pallina finisce nel metà campo dell'avversario (la pallina è stata colpita[31] ed è passata dal nostro campo[29] al lato dell'avversario[32], inoltre non stiamo in attesa del servizio[27] o dell'inizio del gioco[26])
        if current_state[32] and current_state[31] and not current_state[27] and not current_state[26] and previous_state[29]:
            reward += 1

        # pallina finisce nella mia metà campo (non si è in attesa del servizio [27] o inizio gioco[26] e la pallina passa dal campo dell'avversario[32] al mio campo[29])
        if current_state[29] and not current_state[27] and not current_state[26] and previous_state[32]:
            reward -= 1

        # La pallina tocca il campo dell'avversario(prima la pallina non aveva toccato il campo e poi lo tocca[33])
        if not previous_state[33] and current_state[33]:
            reward += 10

        # La pallina tocca il nostro campo (prima la pallina non avevat toccato il nostro campo e poi lo tocca[30])
        if not previous_state[30] and current_state[30]:
            reward -= 10

        # L'avversario fa Punto(il suo score attauale è maggiore del precedente[35])
        if current_state[35] > previous_state[35]:
            reward -= 15

        # Noi facciamo punto( score attuale maggiore del precedente[34])
        if current_state[34] > previous_state[34]:
            reward += 20

        return reward
class AutoPlayerInterface:
    def __init__(self):
        self.stance = [
            self.make_stance(0.3, 0, 0.3, 0.3, -0.6-0.2),
            self.make_stance(0.3, 2.7, -1.3, -1.8, +0.4-0.1),
            self.make_stance(0.3, 0.4, -1, -1.3, +2)
        ]
        self.stance_height = [0.17, 0.17, 0.6]
        self.stance_dy = [-0.32, +0.08, -0.35]
        self.chosen_stance = 0
        self.freeze_stance = 0.0

    def make_stance(self, a, j3, j5, j7, j9):
        jp = get_neutral_joint_position()
        jp[3] += a * j3
        jp[5] += a * j5
        jp[7] += a * j7
        jp[9] += a * j9
        return jp

    def update(self, state):
        px, py, pz = state[11:14]
        bx, by, bz = state[17:20]
        vx, vy, vz = state[20:23]
        if vy > 0 or state[31]:
            jp = self.stance[self.chosen_stance].copy()
            jp[1] = bx
            return jp
        self.choose_stance(state)
        jp = self.stance[self.chosen_stance].copy()
        self.choose_position(state, jp)
        return jp

    def choose_stance(self, state):
        px, py, pz = state[11:14]
        bx, by, bz = state[17:20]
        vx, vy, vz = state[20:23]
        dist = np.linalg.norm([px-bx, py-by, pz-bz])
        if not state[28] or dist < 0.1 or self.freeze_stance > 0.0:
            return
        g = 9.81
        d = 0.05
        minz = bz
        while by > -0.5 and bz > 0.0:
            by += vy * d
            bz += vz * d
            vz -= g * d
            minz = min(minz, bz)
        curr = self.chosen_stance
        if minz > 0.35:
            self.chosen_stance = 2
        elif by > 0 and by < 0.30 and not state[30]:
            self.chosen_stance = 1
        elif by < 0 and by > -0.2:
            self.chosen_stance = 0
        elif curr == 2:
            self.chosen_stance = 0
        if self.chosen_stance != curr:
            self.freeze_stance = 0.75

    def choose_position(self, state, jp):
        px, py, pz = state[11:14]
        bx, by, bz = state[17:20]
        vx, vy, vz = state[20:23]
        dist = np.linalg.norm([px-bx, py-by, pz-bz])
        vel = np.linalg.norm([vx, vy, vz])
        if state[27] or vel < 0.05:
            jp[1] = bx
            return
        extra_y = 0.0
        if dist < vel * 1.5 * DT:
            extra_y = 0.3
        d = 0.05
        g = 9.81
        while vz > 0 or bz + d * vz >= pz:
            bx += d * vx
            by += d * vy
            bz += d * vz
            vz -= d * g
        jp[1] = bx
        dy = py - state[0]
        jp[0] = by - dy + extra_y
        jp[10] -= (bx * 0.3 + vx * 0.01)

def get_neutral_joint_position():
    jp = [0.0] * JOINTS
    jp[0] = -0.3
    jp[2] = np.pi
    a = np.pi / 3.8
    jp[5] = a
    jp[7] = a
    jp[9] = np.pi / 3.5
    jp[10] = np.pi / 2
    return jp