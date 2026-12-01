# Presenting Mind Maze

## A short explanation

“Scientists recorded brain signals while people imagined four movements. I used those recordings to train a computer to recognize the movements. In this demonstration, each predicted movement becomes a direction in a maze. The computer sometimes gets it wrong, so I compare moving every time with waiting when the computer is unsure. I measure both how often accepted commands are correct and how many commands the waiting rule skips.”

This is a suggested presentation script, not a claim that a live participant is controlling the maze. Review the implementation and assistance disclosure before presenting it in your own voice.

## Walkthrough

1. Open `docs/index.html` and leave **Compare both** selected.
2. Explain the controls: left hand means left, right hand means right, feet means up, and tongue means down.
3. Press **Step**. Point to the recorded label, the model's prediction and its confidence score. The label is the answer used to score the prediction; it is not an input to the movement rule.
4. Press **Correct + accepted** to show a correct prediction. Explain that this button jumps to an example and resets the counters.
5. Press **Wrong + accepted** to show that high confidence does not guarantee correctness. If that participant has no such example, the demo says so; choose another participant.
6. Press **Skipped command**. The always-move character follows the prediction while the waiting character stays still. A skipped trial is not retried.
7. Press **Reset**, then **Play** to watch an unselected sequence of trials. Press **Pause** to explain a moment.
8. Show the full-test table. It includes all eligible test trials, not only the example shown on screen. Compare accepted accuracy and coverage together.
9. Use figures/confusion_matrix.png to discuss which movements the model mixed up. Use results/participant_metrics.csv to show that the model does not work equally well for everyone.

## Questions to be ready for

**Is it reading your mind?** No. It classifies previously recorded signals into four instructed imagery classes.

**Why not just wait every time?** That would avoid wrong moves but accomplish nothing. The experiment reports coverage as well as accuracy so this cost is visible.

**Why does a correct command sometimes hit a wall?** Classification correctness and maze layout are separate. The recordings were collected without this maze; their directions are not a planned route.

**Is a confidence score of 80% an 80% guarantee?** No. The model scores have not been calibrated against observed probabilities.

**How did you keep the final test fair?** Training, validation and test examples were separated by recording runs and sessions. Training alone supplied normalization settings. Validation selected the checkpoint and threshold. The test session was evaluated after those decisions were locked.

**Would it work on a new person?** That was not tested. All nine people appear in development and test sessions.

**What did Codex do?** Codex assisted with planning, code, execution, verification, figures and report drafting. The EEG recordings came from the public dataset, and the reported numbers were computed from the trained model's predictions.
