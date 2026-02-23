# microRL

A minimal, dependency-free Python implementation of Reinforcement Learning using the REINFORCE (Policy Gradient) algorithm.

This project is deeply inspired by Andrej Karpathy's [microGPT](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95). It extracts the pure-Python scalar Autograd engine from that gist and repurposes it to train an agent in a 1D environment instead of a language model.

### Features

* **Zero dependencies:** Built entirely in pure Python (requires only `math` and `random`).
* **Custom Autograd Engine:** Dynamically builds a computation graph to calculate gradients via the chain rule.
* **Minimal Environment:** Includes a custom 1D grid-world to demonstrate policy network training.

### Usage

Simply run the script to watch the agent learn to reach its goal over 500 episodes:

```bash
python microrl.py

```