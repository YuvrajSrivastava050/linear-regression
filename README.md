# Linear Regression from Scratch

## What I tried
In this project, I tried to implement linear regression from scratch using NumPy instead of using sklearn directly.

Initially, I only knew that linear regression is about fitting a line to data, but I didn’t understand how the model actually learns that line.

## What confused me
At first, I was confused about how the slope (m) and intercept (b) get updated. I also didn’t understand why we use squared error instead of just normal error.

Gradient descent was also not very clear to me in the beginning.

## What I figured out
While implementing it step by step, I realized that the model starts with a random line and then keeps adjusting it to reduce the error.

The loss function, which is basically the mean squared error, shows us how far off our predictions are from what's actually happening. And then we have the gradients, which are like a guide that helps us figure out how to tweak the parameters so we can lower that error and get better results.

I also tried changing the learning rate and found that if it's set too high, the model doesn't work properly and becomes unstable. On the other hand, if it's set too low, the model takes a long time to learn anything. This means you have to find a balance when setting the learning rate, so the model can learn quickly without becoming unstable.

## Results
The model did a great job of fitting a line to the data. As time went on, the loss got smaller, which means the model was getting better at learning from the data. This is a good sign that the model is working as it should.

I also checked my code against the LinearRegression function from sklearn and found that the slope and intercept values were pretty much the same, which made me confident that my implementation was working right.

## What I learned
This project helped me understand that linear regression is not just drawing a line, but an optimization problem where we try to minimize the error.

Building it from the ground up really helped me grasp the inner workings of machine learning models, and now I have a much deeper understanding of how they actually function.