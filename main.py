from agent import ModelBasedAgent, QLearningAgent
from maze import Maze
from policy import ValueIterationPolicy

if __name__ == "__main__":
    # Create (deterministic) maze
    maze = Maze(rewards={(0, 0): 10, (1, 0): -2, (2, 0): 0, (2, 2): -10, (3, 2): -10, (3, 3): 40},
                start_coor=(2, 0), stop_coors=[(0, 0), (3, 3)],
                prob_action_success=1)
    print(maze)

    # TODO: Create an agent and simulate a run through the maze


    # Uncomment onderstaand voor Value Iteration
    # policy = ValueIterationPolicy(maze=maze, actions=maze.get_actions(), states=maze.get_states(), discount_factor=1.0)
    # agent.set_policy(policy)
    # agent.simulate(verbose=True, show_maze=True)
    # print(policy)
    # maze.reset()

    # Uncomment onderstaande voor Q-Learning
    # q_agent = QLearningAgent(maze=maze, actions=maze.get_actions(), epsilon=.1, gamma=1.0)
    # q_agent.q_learning(learning_rate=1, episodes=250000)
    # q_agent.policy.draw()
