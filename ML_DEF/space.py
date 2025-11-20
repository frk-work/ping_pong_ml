import numpy as np
from gym import spaces
from client import STATE_DIMENSION

class Space:
    def __init__(self):
        # Limiti inferiori e superiori per l'azione
        action_low = np.array([-0.3, -0.8, np.pi, -np.pi/8, 0, 0, 0, np.pi/6, 0, -3*np.pi/4, -np.inf])
        action_high = np.array([0.3, 0.8, np.pi, np.pi/3, 0, np.pi/3, 0, np.pi/2, 0, 3*np.pi/4, np.inf])
        
        # Definizione dello spazio delle azioni
        self.action_space = spaces.Box(low=action_low, high=action_high, dtype=np.float32)
        
        # Definizione dello spazio delle osservazioni
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(STATE_DIMENSION+1,), dtype=np.float32)
