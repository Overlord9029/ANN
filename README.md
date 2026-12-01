The learning loop

1.Forward pass. Patient features go through the hidden layers (ReLU), which combine them into risk patterns, for example high glucose together with high BMI and older age.

2.Loss. Binary cross-entropy compares the predicted probability with the real diagnosis and penalizes confident wrong predictions heavily.

3.Backpropagation and Adam. The weights are adjusted to reduce that error. Features that predict diabetes well receive larger weights.

4.Repeat over many epochs, in mini-batches of 16 or 32 patients.

5.Validation check each epoch. The network is tested on patients it hasn't trained on.

6.Early stopping. When validation loss stops improving for 15 epochs, training halts and the best weights are restored. This stops the network from memorizing the 768 patients instead of learning general diabetes patterns.

Summary

The network starts with random weights and, through repeated feedback on diagnosed patients, gradually learns which combinations of glucose, BMI, age and other factors signal diabetes. The pipeline is designed so that this learning stays honest (validation and early stopping), fair to the minority class (class weights) and medically sensible (missing-value handling, threshold tuning favoring recall).
