import random
from dataclasses import dataclass
from enum import Enum

import numpy as np
import os

os.system("")   # Fixes problem with showing colors in Windows terminals.


class Actions(Enum):
    """
    Possible actions in the maze environment.

    An agent in the maze environment should have access to these actions.
    """
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    def __str__(self):
        """Give a one-character representation of an action."""
        action_str = {0: "↑", 1: "→", 2: "↓", 3: "←", 4: "•"}
        return action_str[self.value]

    def __repr__(self):
        return str(self) + ' (' + str(self.value) + ')'


@dataclass(frozen=True)
class State:
    """ State consists of position (i.e. coordinate), reward and if run is terminated. """
    position: tuple
    reward: int = 0
    is_terminal: bool = False

    def __str__(self):
        return str(self.position)

    def __repr__(self):
        if self.is_terminal:
            return "*" + str(self.position) + "*"
        else:
            return str(self.position)


class Maze:
    actions = Actions

    @staticmethod
    def get_actions():
        """Retrieve all possible actions within the maze."""
        return tuple(Maze.actions)

    def __init__(self, shape=(4, 4), default_reward=-1, rewards=None,
                 start_coor=(0, 0), stop_coors=None,
                 prob_action_success=1.0):

        self.shape = shape
        self.start_coor = start_coor

        self.stop_coors = list()
        if stop_coors is not None:
            self.stop_coors = stop_coors

        self.transitions = self.__generate_transitions(prob_action_success)

        # Set rewards per coordinate
        self.rewards = np.full(shape, default_reward)
        if rewards is not None:
            for coor, reward in rewards.items():
                self.rewards[coor] = reward

        self.reset()

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        """
        Create pretty string of the maze.

        Note that the numpy matrix is transposed and flipped vertically with 
        respect to regular graph coordinates.
        """
        maze_str = "┌" + "─" * (6 + 1) * self.shape[0] + "┐\n"
        reset = False

        # Iterate over reward values, but flip matrix vertically
        for x in range(self.shape[0] - 1, -1, -1):
            maze_str += '│'
            for y in range(self.shape[1]):
                # Green text for start position
                if self.start_coor == (y, x):
                    maze_str += "\x1b[" + ("3;" if self.state.position == (y, x) else "0;") + "32m"
                    reset = True

                # Red text for stop position(s)
                elif (y, x) in self.stop_coors:
                    maze_str += "\x1b[" + ("3;" if self.state.position == (y, x) else "0;") + "31m"
                    reset = True

                # Bright white text for current position
                elif self.state.position == (y, x):
                    maze_str += "\x1b[3;34m"
                    reset = True

                # Show reward
                maze_str += f"{self.rewards[y, x]:>6} "

                # Reset text color
                if reset:
                    reset = False
                    maze_str += "\x1b[0m"

            maze_str += '│\n'

        maze_str += "└" + "─" * (6 + 1) * self.shape[0] + "┘\n"
        return maze_str

    def get_state(self, pos):
        """Generate state out of a maze coordinate."""
        return State(pos, self.rewards[pos], pos in self.stop_coors)

    def get_states(self):
        """Generate all possible states of this maze."""
        return [self.get_state((x, y)) for x in range(self.shape[0]) for y in range(self.shape[1])]

    def get_current_state(self):
        """Retrieve current state of the maze."""
        return self.state

    def get_next_state(self, state, transition):
        """
        Generate next state out of a maze coordinate and given transition.
        :param state:
        :param transition: a tuple (delta x, delta y) which is the value of an element of maze.transitions
        :return:
        """
        next_x = max(0, min(self.shape[0] - 1, state.position[0] + transition[0]))
        next_y = max(0, min(self.shape[1] - 1, state.position[1] + transition[1]))
        next_pos = (next_x, next_y)
        return self.get_state(next_pos)

    def step(self, action, state: State = None):
        """
        Determine next state of the maze given the action performed in the current state.

        Next state is given by coordinate after a move, which is limited by the maze size.
        """
        # No change and no reward if in terminal state
        if self.is_terminated():
            return None, 0

        else:
            cur_state = state
            if state is None:
                cur_state = self.state

            if cur_state.is_terminal:
                return cur_state, 0

            transitions_probs = self.transitions[action]
            effects, probs = zip(*transitions_probs.items())
            effect = random.choices(effects, weights=probs, k=1)[0]

            next_state = self.get_next_state(cur_state, effect)

            # Progress if in a simulation
            if state is None:
                self.state = next_state

            return next_state, next_state.reward

    def reset(self, random_start=False):
        """Reset maze into starting state."""
        start_pos = self.start_coor
        if random_start:
            start_pos = random.randrange(self.shape[0]), random.randrange(self.shape[1])

        self.state = self.get_state(start_pos)

        return self.state

    def is_terminated(self):
        """Determine whether maze is in a terminal state."""
        return self.state.is_terminal

    def __generate_transitions(self, s=1.0):
        """Generate transition matrix based on the probability that an action succeeds."""
        f = (1.0 - s) / (len(self.actions)-1)

        transitions = {
            Actions.LEFT:   {(-1, 0): s, (0, 1): f, (1, 0): f, (0, -1): f},
            Actions.UP:     {(-1, 0): f, (0, 1): s, (1, 0): f, (0, -1): f},
            Actions.RIGHT:  {(-1, 0): f, (0, 1): f, (1, 0): s, (0, -1): f},
            Actions.DOWN:   {(-1, 0): f, (0, 1): f, (1, 0): f, (0, -1): s},
        }

        return transitions


if __name__ == "__main__":
    maze = Maze(rewards={(0, 0): 10, (1, 0): -2, (2, 0): 0, (2, 2): -10, (3, 2): -10, (3, 3): 40},
                start_coor=(2, 0), stop_coors=[(0, 0), (3, 3)],
                prob_action_success=.7)
    
    print(maze)
