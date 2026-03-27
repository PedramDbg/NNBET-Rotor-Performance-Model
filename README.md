\# NN-BET Rotor Performance Model



This project presents NN-BET, a hybrid Neural Network + Blade Element Theory model for fast and accurate rotor load prediction using rotor geometry, operating conditions, and airfoil data. The neural network predicts mean inflow, which is then used within BET to compute aerodynamic loads.



\## Files

\- data\_gen.py – Generate BEMT dataset

\- AMP.py – Blade Element Momentum Theory solver

\- nnbet\_training.py – Neural network training

\- pinn\_model.py – Neural network model

\- run\_axial.py – Axial flight simulation

\- run\_forward\_\*.py – Forward flight simulations



\## Notes

Large datasets and trained models are excluded from this repository using `.gitignore`.



\## Author

Pedram H. Dabaghian

PhD Student – Mechanical \& Aerospace Engineering  

Oklahoma State University

