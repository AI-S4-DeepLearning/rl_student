from abc import ABC

from maze import Maze
from policy import RandomPolicy, Policy, EpsilonGreedyPolicy


class Agent(ABC):
    def __init__(self, maze, actions):
        self.maze = maze
        self.policy = RandomPolicy(Maze.get_actions())

        # If agents actions are not explicitly stated,
        # retrieve actions defined in the environment
        self.actions = actions
        if self.actions is None:
            self.actions = maze.get_actions()

    def get_actions(self):
        return self.actions

    def set_policy(self, policy: Policy):
        """Set policy for this agent."""
        self.policy = policy

    def move(self, state):
        """Select action to perform based on given state."""
        return self.policy.select_action(state)

    def reset(self, random_start=False):
        """Reset agent and its environment."""
        return self.maze.reset(random_start=random_start)

    def simulate(self, random_start=False, verbose=False, show_maze=False):
        """
        Create an episode by performing a simulation run in the maze.

        An episode consists of:
        * a list of states
        * a list of actions
        * a list of rewards
        """
        self.reset(random_start=random_start)

        states, actions, rewards = [], [], []

        state = self.maze.get_current_state()
        while not self.maze.is_terminated():
            states.append(state)

            action = self.move(state)
            actions.append(action)

            state, reward = self.maze.step(action)
            rewards.append(reward)

            if verbose:
                print(f"{len(actions):>6}. {action} moves to {state} with reward {reward}")
            if show_maze:
                print(self.maze)

        return states, actions, rewards


class ModelBasedAgent(Agent):
    def __init__(self, maze, actions=None):
        super().__init__(maze, actions)

        self.values = dict()
        self.reset_values()

    def __repr__(self):
        agent_str = f"Agent with {self.policy}\n"

        # Show expected rewards
        agent_str += f"\tExpected rewards (value function):\n"

        for y in range(self.maze.shape[1] - 1, -1, -1):
            agent_str += '\t\t'
            for x in range(self.maze.shape[0]):
                state = self.maze.get_state((x, y))
                agent_str += f" {self.values[state]:>6.1f} "
            agent_str += '\n'

        return agent_str

    def __str__(self):
        return self.__repr__()

    def reset_values(self):
        """Reset the value function."""
        for state in self.maze.get_states():
            self.values[state] = .0


class QLearningAgent(Agent):
    def __init__(self, maze, actions=None, epsilon=.1, gamma=1.0):
        super().__init__(maze, actions)
        self.policy = EpsilonGreedyPolicy(maze, actions, epsilon=epsilon)
        self.gamma = gamma

    def q_learning(self, learning_rate=1, episodes=25000):
        # TODO: Implement Q-learning algorithm here
        pass

        