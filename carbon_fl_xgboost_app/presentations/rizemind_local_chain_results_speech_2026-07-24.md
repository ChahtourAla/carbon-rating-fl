# Rizemind Local-Chain Results Speech

## Opening

Today I want to present the current status of the Rizemind part of the project, the results that I obtained on the local chain, and what these results tell us about the training behavior.

Before going into the numbers, I want to quickly remind you where I stopped in the previous stage. In the previous stage, I finished the Rizemind integration inside the federated XGBoost project. I also verified that the full workflow was running on my machine with the local blockchain network. After that, I fixed the main runtime issues, especially the validation flow, the early stopping behavior, and the blockchain round synchronization. So at this point, the framework integration is done and the local-chain pipeline is working correctly.

In this presentation, I will follow the same structure as the document. First, I will remind the current stage. Then I will explain how to read the metrics. After that, I will present the main result summary, then the detailed comparison from local epoch 1 to local epoch 8, then I will explain what changes when we increase the number of local epochs, why the Rizemind setup behaves differently from the baseline federated learning setup, why epoch 3 is the best overall result, and finally I will finish with the next step.

## 1. Current Project Stage

So, in the first section of the document, the main message is that the technical integration stage is complete.

At this stage, the Rizemind framework is connected correctly to the Flower federated learning workflow. The authentication, contribution scoring, blockchain audit outputs, and local-chain execution are all working. Also, the model selection logic is now correct, because centralized validation and early stopping were fixed. So from a technical point of view, we are no longer in the integration phase. We are now in the result analysis and optimization phase.

Then, after reaching this stage, I started a focused experiment. I kept the same selected XGBoost hyperparameters, and I only changed one thing: the number of local epochs, from 1 up to 8. The goal was to understand how this single parameter affects the model under Rizemind.

## 2. How to Read the Metrics

In the second section of the document, I explain the metrics that matter the most.

The first one is accuracy. Accuracy tells us how many predictions are correct overall.

The second one is macro-F1. This metric is more important for this analysis, because it measures how balanced the model is across all classes. So it is not only about predicting the largest class well. It tells us whether the model is performing well in a balanced way.

Then we also look at the best round. The best round tells us where the model reaches its best quality during training.

And finally, we look at early stopping. Early stopping helps us know if the model stopped improving and whether the system selected the best point automatically.

So when I discuss the results, the main quality metric I focus on is macro-F1, especially the final test macro-F1.

## 3. Main Result Summary

Now I move to the main result summary.

The most important finding is this: under Rizemind local-chain, the best local epoch is not 8.

In the baseline federated learning setup without Rizemind, local epoch 8 gave the best result. But after moving to Rizemind local-chain, the best overall result moved to local epoch 3.

This is the key result of the whole experiment.

If I summarize the outcome very simply, local epochs 2, 3, and 4 gave the strongest results. Among them, epoch 3 is the best overall choice. It gave the best final test macro-F1, which is 0.6559, and also a strong final test accuracy of 0.7453.

Epoch 4 gave the highest final test accuracy, which is 0.7707, but its macro-F1 is lower than epoch 3. So if I only wanted the highest accuracy, I could choose epoch 4. But if I want the best balanced model across classes, epoch 3 is the better choice.

So the summary is simple: epoch 3 is the best overall Rizemind result, while epoch 4 is the best only for accuracy.

## 4. Rizemind Results by Local Epoch

Now I go to the detailed comparison from epoch 1 to epoch 8.

Epoch 1 is very stable, but it learns slowly. It keeps improving for a long time, and its best round is very late, at round 47. So it is stable, but it does not give the best final test macro-F1.

Epoch 2 improves the final test result clearly.

Epoch 3 gives the best final test macro-F1 and also strong accuracy. This is why I consider it the best overall run.

Epoch 4 still performs well, and in fact it gives the highest final test accuracy. But again, its class balance is weaker than epoch 3.

Then after epoch 4, the behavior changes a lot.

For epochs 5, 6, 7, and 8, the best round is already round 1. This is very important, because it tells us that the model reaches its peak too early and then stops improving in a useful way.

So when we look at the full table, we can clearly separate the epochs into three zones:

The first zone is epoch 1, which is safe but slow.

The second zone is epochs 2, 3, and 4, which is the best balance zone.

And the third zone is epochs 5 to 8, where the model becomes too aggressive and the final quality goes down.

## 5. What Changes When Local Epochs Increase?

This section is about the pattern behind the table.

The main pattern is that when I increase the number of local epochs, the model reaches its best round earlier and earlier.

For example, epoch 1 reaches its best round at 47.

Epoch 2 reaches its best round at 30.

Epoch 3 reaches it at 21.

Epoch 4 reaches it at 10.

And from epoch 5 to epoch 8, the best round is already round 1.

So the meaning is very clear. When local epochs are small, learning is slower but more stable. When local epochs are medium, the model gets a good balance between learning and stability. But when local epochs become too large, the clients train too much alone, so the global model becomes less stable after aggregation.

So increasing local epochs makes the model peak earlier, and after a certain point, it hurts the final result.

## 6. Why Rizemind Is Different from the Baseline FL Setup

This is the most important explanation part.

The question is: why was epoch 8 the best in the baseline FL setup, but not the best in the Rizemind setup?

The answer is that the training environment changed.

In the baseline FL setup, we only had the normal federated learning loop. So the system could tolerate stronger local updates.

But in the Rizemind local-chain setup, each round is heavier. We now have decentralized evaluation, contribution scoring, blockchain bookkeeping, and local-chain synchronization. Because of that, the system becomes more sensitive to large local updates.

In simple English, when local epochs are too high, each client trains too much alone before sending its update. That means the updates become stronger and also more different from each other. When the server combines these stronger and more different updates, the global model becomes less stable.

So in the baseline setup, local epoch 8 was still acceptable. But in the Rizemind setup, smaller local updates are safer. That is why the best local epoch moved from 8 to 3.

## 7. Why Epoch 3 Is the Best Overall Result

Now I focus only on the best result.

Epoch 3 is the best overall result because it gives the best final test macro-F1, which is 0.6559, and still keeps a strong final test accuracy of 0.7453.

This means epoch 3 gives the best balance between overall correctness and balanced class performance.

Epoch 4 gives higher accuracy, but lower macro-F1. So epoch 4 is more attractive if I only care about total correct predictions. But because this is a multiclass problem and class balance matters, macro-F1 is more important here. For that reason, epoch 3 is the strongest final choice.

So if I want the best balanced Rizemind model, I choose local epoch 3.

## 8. Final Takeaways and Next Step

To finish, I want to highlight the final conclusions.

First, the Rizemind integration is complete and stable on the local network.

Second, the local-chain experiment shows that the best local epoch under Rizemind is 3, not 8.

Third, the best Rizemind result is now very close to the baseline federated learning result without Rizemind.

The baseline FL result with epoch 8 reached a final test macro-F1 of 0.6699.

The best Rizemind result, which is epoch 3, reached a final test macro-F1 of 0.6559.

So the gap is only around 0.014, which means the Rizemind result is now very close to the baseline result.

This is important because it shows that after the integration work and the training adjustments, the model keeps strong performance even after moving into the Rizemind environment.

So right now, we have a good and clear result from the local-chain stage.

The next step is to move from the local network to the Rizemind testnet. I will run the same federated learning model there, and after that I will generate plots and visual analysis to explain the results more clearly.

So in summary, the integration is done, the local-chain experiments are done, the best local epoch is now identified as 3, the results are close to the baseline FL result, and the next step is the testnet execution and the final visual analysis.
