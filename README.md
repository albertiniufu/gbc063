# GBC063 — Inteligência Artificial

Materiais da disciplina **GBC063 — Inteligência Artificial** (UFU/FACOM): slides, resumos (handouts) e simuladores interativos que rodam no navegador.

**Pergunta do curso:** "Como construir agentes que tomam boas decisões?"

> **Arena TankGrid:** o pacote do desafio está em [`arena/`](arena/).
> Leia o [`README da arena`](arena/README.md) para instalar, treinar e
> submeter; o zip pronto está em
> [`gbc063-arena-alunos.zip`](gbc063-arena-alunos.zip). O template inicial
> é mínimo de propósito; treinar e melhorar o agente é o desafio.
>
> ![TankGrid em ação](arena/demo.gif)

## Aulas

| Aula | Slides | Resumo | Simulador | Atividades | Extras |
|------|--------|--------|-----------|------------|--------|
| 1 — Introdução à Aprendizagem por Reforço | [PDF](aula01/aula01.pdf) | [PDF](aula01/handout-aula01.pdf) | [Mars Rover](https://albertiniufu.github.io/gbc063/aula01/aula01-iterativa-mars-rover.html) | — | [Nota Bellman](aula01/nota-bellman.pdf) |
| 2 — Decisões com modelo do mundo | [PDF](aula02/aula02.pdf) | [PDF](aula02/handout-aula02.pdf) | [MDPs](https://albertiniufu.github.io/gbc063/aula02/interativo-aula02.html) | — | — |
| 3 — Avaliação de política sem modelo | [PDF](aula03/aula03.pdf) | [PDF](aula03/handout-aula03.pdf) | [Avaliação de política](https://albertiniufu.github.io/gbc063/aula03/simulador-avaliacao.html) | — | [Referência](aula03/referencia-aula03.pdf) |
| 4 — Controle sem modelo e aproximação de função valor | [PDF](aula04/aula04.pdf) | [PDF](aula04/handout-aula04.pdf) | [Demos](https://albertiniufu.github.io/gbc063/aula04/aula04-demos.html) · [Q-Learning](https://albertiniufu.github.io/gbc063/simuladores/q-learning-simulador.html) · [Crawler Bot](https://albertiniufu.github.io/gbc063/aula04/aula04-lab-crawler.html) · [DQN](https://albertiniufu.github.io/gbc063/simuladores/dqn.html) | [Q-Learning](atividades/0_qlearning.ipynb) · [DQN (Atari)](atividades/1_deep_qlearning.ipynb) | — |
| 5 — Gradientes de política I | [PDF](aula05/aula05.pdf) | [PDF](aula05/handout-aula05.pdf) | [Lab. gradiente](https://albertiniufu.github.io/gbc063/aula05/aula05-laboratorio-gradiente-de-politica.html) · [Lab. gradiente — versão CartPole](https://albertiniufu.github.io/gbc063/aula05/aula05-laboratorio-gradiente-de-politica-v2.html) | [REINFORCE](atividades/2_reinforce.ipynb) | — |
| 6 — Gradientes de política II: variância, confiança e PPO | [PDF](aula06/aula06.pdf) | [PDF](aula06/handout-aula06.pdf) | — | [A2C](atividades/3_a2c.ipynb) | — |
| 7 — PPO e GAE | [PDF](aula07/aula07.pdf) · [HTML](https://albertiniufu.github.io/gbc063/aula07/aula07-ppo.html) | [PDF](aula07/handout-aula07.pdf) | — | [PPO](atividades/4_ppo.ipynb) | — |

## Listas de exercícios

| Lista | Aula | PDF |
|-------|------|-----|
| 1 | Introdução à Aprendizagem por Reforço | [PDF](https://albertiniufu.github.io/gbc063/listas/lista1.pdf) |
| 2 | Decisões com modelo do mundo | [PDF](https://albertiniufu.github.io/gbc063/listas/lista2.pdf) |
| 3 | Avaliação de política sem modelo | [PDF](https://albertiniufu.github.io/gbc063/listas/lista3.pdf) |
| 4 | Controle sem modelo e aproximação de função valor | [PDF](https://albertiniufu.github.io/gbc063/listas/lista4.pdf) |
| 5 | Gradientes de política I | [PDF](https://albertiniufu.github.io/gbc063/listas/lista5.pdf) |
| 6 | Gradientes de política II: variância, confiança e PPO | [PDF](https://albertiniufu.github.io/gbc063/listas/lista6.pdf) |
| 7 | PPO e GAE | [PDF](https://albertiniufu.github.io/gbc063/listas/lista7.pdf) |

## Conteúdo extra

As aulas 1–7 são o conteúdo programático atual da disciplina. O material das aulas 8–14 foi mantido em `conteudo_extra/` como referência, fora do conteúdo atual.

| Aula | Slides | Resumo | Simulador |
|------|--------|--------|-----------|
| 8 — Imitação, aprendizado de recompensa e RLHF | [PDF](conteudo_extra/aula08/aula08.pdf) | [PDF](conteudo_extra/aula08/handout-aula08.pdf) | — |
| 9 — Bandidos e arrependimento | [PDF](conteudo_extra/aula09/aula09.pdf) | [PDF](conteudo_extra/aula09/handout-aula09.pdf) | — |
| 10 — Aprendizado rápido II | [PDF](conteudo_extra/aula10/aula10.pdf) | [PDF](conteudo_extra/aula10/handout-aula10.pdf) | — |
| 11 — Bandits bayesianos | [PDF](conteudo_extra/aula11/aula11.pdf) | [PDF](conteudo_extra/aula11/handout-aula11.pdf) | [Bandits](https://albertiniufu.github.io/gbc063/conteudo_extra/aula11/interativo-aula11.html) |
| 12 — Aprendizagem rápida em MDPs | [PDF](conteudo_extra/aula12/aula12.pdf) | [PDF](conteudo_extra/aula12/handout-aula12.pdf) | — |
| 13 — MCTS e a família AlphaZero | [PDF](conteudo_extra/aula13/aula13.pdf) | [PDF](conteudo_extra/aula13/handout-aula13.pdf) | [MCTS](https://albertiniufu.github.io/gbc063/conteudo_extra/aula13/lab13-mcts.html) |
| 14 — MCTS II: AlphaZero | [PDF](conteudo_extra/aula14/aula14.pdf) | [PDF](conteudo_extra/aula14/handout-aula14.pdf) | [Lig-4](https://albertiniufu.github.io/gbc063/conteudo_extra/aula14/laboratorio-mcts.html) |
