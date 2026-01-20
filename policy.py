import math
from abc import ABC, abstractmethod
import random

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.tri import Triangulation


class Policy(ABC):
    """Abstract class for policies. A policy determines an action given a state."""

    def __init__(self, actions):
        self.actions = actions

    @abstractmethod
    def select_action(self, state):
        pass

    @abstractmethod
    def __str__(self):
        return "[no policy]"


class RandomPolicy(Policy):
    """Random policy. Every action is selected randomly from available actions."""

    def __init__(self, actions):
        super().__init__(actions)

    def select_action(self, state):
        return random.choice(self.actions)

    def __str__(self):
        return "Random Policy"


class ValueIterationPolicy(Policy):
    def __init__(self, actions, states, maze, discount_factor=1):
        super().__init__(actions)

        self.value_function = {}
        self.policy = {}
        self.maze = maze
        self.discount_factor = discount_factor
        self.states = states

        # Create empty value function
        for state in states:
            self.value_function[state] = .0
            self.policy[state] = None

        self.__value_iteration(discount=discount_factor)

    def __str__(self):
        """Create pretty string representation of the policy."""
        # Policy name
        policy_str = "Value Iteration Policy\n"

        # Show value function
        policy_str += "\tValue function:\n"

        for y in range(self.maze.shape[1] - 1, -1, -1):
            policy_str += '\t\t'
            for x in range(self.maze.shape[0]):
                state = self.maze.get_state((x, y))
                policy_str += f" {self.value_function[state]:>6.2f} "
            policy_str += '\n'

        # Show policy
        policy_str += "\tPolicy:\n"
        for y in range(self.maze.shape[1] - 1, -1, -1):
            policy_str += '\t\t'
            for x in range(self.maze.shape[0]):
                state = self.maze.get_state((x, y))
                action = self.policy[state]
                if action is None:
                    action = '×'
                policy_str += f" {action} "
            policy_str += '\n'

        return policy_str

    def select_action(self, state):
        """Select action based on optimal policy as estimated by value iteration."""
        return self.policy[state]

    def __value_iteration(self, threshold=.01, discount=1, verbose=False):
        """
        Estimate optimal policy given the markov decision process.

        This function implements value iteration. Note that it requires full knowledge of
        the states, transition probabilities and rewards of the MDP.

        Returns nothing, but updates self.value_function and self.policy.
        """
        delta = threshold * 2
        iteration = 0

        # TODO: Implement value iteration here


class QTablePolicy(Policy):
    def __init__(self, maze, actions):
        super().__init__(actions)
        self.maze = maze
        self.q_table = dict()

    def set_q_value(self, state, action, q_value):
        """Set the reward of given state-action pair in the Q-table."""
        if state not in self.q_table:
            self.q_table[state] = dict()
            for possible_action in self.actions:
                self.q_table[state][possible_action] = 0

        self.q_table[state][action] = q_value

        return True

    def get_q_value(self, state, action):
        """Get the reward of given state-action pair in the Q-table."""
        if state in self.q_table and action in self.q_table[state]:
            return self.q_table[state][action]
        return 0

    def select_greedy(self, state):
        """
        Select action based on optimal policy from q-table
        """
        # TODO: Implement action selection here
        pass
        
        
    def __str__(self, show_q=False):
        """Create pretty string representation of the policy."""
        # Policy name
        policy = dict()
        values = dict()
        policy_str = f"ε-soft Policy (ε = {self.epsilon})\n"

        if show_q:
            policy_str += "\tQ-table:\n"
        for state in self.q_table.keys():  # self.states:
            actions_rewards = self.q_table[state]
            max_reward = max(actions_rewards.values())

            for action, reward in actions_rewards.items():
                if show_q:
                    policy_str += f"\t\t{state}, {str(action):4} = {reward:.2f}"

                if reward == max_reward:
                    # Save best actions for maze lay-out visualisation (see below)
                    policy[state] = action
                    values[state] = reward
                    if show_q:
                        policy_str += '!\n'
                else:
                    if show_q:
                        policy_str += '\n'

        # Show policy
        if self.maze is not None:
            policy_str += "\tPolicy:\n"
            for y in range(self.maze.shape[1] - 1, -1, -1):
                policy_str += '\t\t'
                for x in range(self.maze.shape[0]):
                    state = self.maze.get_state((x, y))
                    action = '?'
                    if state in policy:
                        action = policy[state]
                        if action is None:
                            action = '×'
                    policy_str += f" {action} "
                policy_str += '\n'

            policy_str += "\tValues:\n"
            for y in range(self.maze.shape[1] - 1, -1, -1):
                policy_str += '\t\t'
                for x in range(self.maze.shape[0]):
                    state = self.maze.get_state((x, y))
                    if state in values:
                        policy_str += f" {values[state]:5.1f} "
                    else:
                        policy_str += "   ?   "
                policy_str += '\n'
        else:
            print("Error: cannot convert policy to maze lay-out - no access to maze environment.")

        return policy_str

    def draw(self):
        # Source: https://stackoverflow.com/questions/66048529/how-to-create-a-heatmap-where-each-cell-is-divided-into-4-triangles
        def triangulation_for_triheatmap(M, N):
            xv, yv = np.meshgrid(np.arange(-0.5, M), np.arange(-0.5, N))  # vertices of the little squares
            xc, yc = np.meshgrid(np.arange(0, M), np.arange(0, N))  # centers of the little squares
            x = np.concatenate([xv.ravel(), xc.ravel()])
            y = np.concatenate([yv.ravel(), yc.ravel()])
            cstart = (M + 1) * (N + 1)  # indices of the centers

            trianglesN = [(i + j * (M + 1), i + 1 + j * (M + 1), cstart + i + j * M)
                          for j in range(N) for i in range(M)]
            trianglesE = [(i + 1 + j * (M + 1), i + 1 + (j + 1) * (M + 1), cstart + i + j * M)
                          for j in range(N) for i in range(M)]
            trianglesS = [(i + 1 + (j + 1) * (M + 1), i + (j + 1) * (M + 1), cstart + i + j * M)
                          for j in range(N) for i in range(M)]
            trianglesW = [(i + (j + 1) * (M + 1), i + j * (M + 1), cstart + i + j * M)
                          for j in range(N) for i in range(M)]
            return [Triangulation(x, y, triangles) for triangles in [trianglesN, trianglesE, trianglesS, trianglesW]]

        M, N = self.maze.shape[0], self.maze.shape[1]  # e.g. 5 columns, 4 rows

        # up, right, down, left
        values = [[], [], [], []]
        for y in range(self.maze.shape[1] - 1, -1, -1):
            for x in range(self.maze.shape[0]):
                state = self.maze.get_state((x, y))
                for action in self.actions:
                    # print(action.__repr__())
                    values[action.value].append(self.get_q_value(state, action))

        values = np.array(values, dtype=float)
        triangul = triangulation_for_triheatmap(M, N)
        fig, ax = plt.subplots()
        imgs = [ax.tripcolor(t, val.ravel(), vmin=0, vmax=40, cmap='RdYlGn', ec='white')
                for t, val in zip(triangul, values)]

        for val, dir in zip(values, [(-1, 0), (0, 1), (1, 0), (0, -1)]):
            val = val.reshape(N, M)
            for i in range(M):
                for j in range(N):
                    v = val[j, i]
                    ax.text(i + 0.3 * dir[1], j + 0.3 * dir[0], f'{v:.2f}', color='k', ha='center', va='center')

        cbar = fig.colorbar(imgs[0], ax=ax)

        ax.set_xticks(range(M))
        ax.set_yticks(range(N))
        ax.invert_yaxis()
        ax.margins(x=0, y=0)
        ax.set_aspect('equal', 'box')  # square cells

        plt.tight_layout()
        plt.savefig('policy.png')


class EpsilonGreedyPolicy(QTablePolicy):
    """
    An epsilon-greedy policy.

    An epsilon-greedy policy selects a random action with probability epsilon. Consequently, it is
    required to know all possible actions in the MDP.
    """
    def __init__(self, maze, actions, epsilon=.1):
        super().__init__(maze, actions)
        self.epsilon = epsilon

    def select_action(self, state):
        """Select action epsilon-greedy."""
        # TODO: Implement epsilon-greedy action selection here
        pass
        
