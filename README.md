# How often will it work? How well will it work?

**[Open the web app](https://benjaminrpreston.github.io/how-often-how-well/)**

Pick settings for the [TensorFlow Playground](https://playground.tensorflow.org/) and see how nets trained with them turn
out over random starting weights and training data: the chance of a good net, and the accuracy of the typical one.

![The web app, set to the XOR dataset with the Playground's default settings](screenshot.png)

A net is good when its accuracy on new points ends within 1 percentage point of the best possible. The predictions come
from a model fitted to 22 million training runs of 2.2 million random settings, and it runs entirely in your browser.

On random settings the model never saw, the chance is typically off by 2.7 points and the typical accuracy by 1. Where the
outcome is mostly luck (a chance between 5% and 95%), that grows to 8.3 and 2. Close to the
Playground's defaults, the chance of a good net is typically off by 7 points.
