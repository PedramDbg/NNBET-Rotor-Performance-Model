This file provides instructions to generate the results of the following paper:
"Machine Learning Based Flight Dynamic Framework for eVTOL Aircraft" Authors: Pedram H. Dabaghian & Atanu Halder

---------- Figure 8. Predictive accuracy of the developed neural network-based models ----------
---------- Figure 9. Predicted loads using neural network-based models ----------

Run the file "plot_r2_loads.py"
	It generates 3 figures:
		1. R2 values for the training (54000 samples) and test (6000 samples) sets [not included in the paper]
		2. R2 values for the test (6000 samples) set [Figure 8]
		3. Predicted (NN-BET) vs Reference (BEMT) loads [Figure 9]

	More information about "plot_r2_loads":
		1. The variable "n=54000" indicates number of samples existing in the training set based on which the NN-BET model was trained.
		2. The dataset used to generate the figures is located at: "./Results/data_pinn/data1-Nsample_54000.npz"
		3. The above-mentioned dataset contains two different subsets: 
			3-1. BEMT dataset: that is the result of the file "data_gen.py" (described below)  
			3-2. NN-BET dataset: that is the result of the file "nnbet_training.py" (described below)

Run "data_gen.py" to generate BEMT dataset
	Considerations:
		1. Before running the code, set the control variables existing in "ann_inp.py": n_randsample & n_subsample
		2. The main data matrix "var_mat" will be automatically imported from "ann_inp.py".
		3. The airfoil used in the paper is NACA4412 operating at a Reynolds number of 500 k that means that the current NN-BET model is just trained for this specific airfoil. 
		4. The airfoil aerodynamic information including: angle of attack, Cl (coefficient of lift) and Cd (coefficient of drag) is located at: 
		   "./data_airfoil/naca4412_500k_full.dat", 
		5. Any other airfoil may be used in this step to generate the required dataset. The only concern is that the format of the airfoil's data file should match the current format, which has 4 columns:
			5-1. Angle of attack ranged [-180, 180] (in degree)
			5-2. Cl (coefficient of lift)
			5-3. Cd (coefficient of drag)
			5-4. Cm (coefficient of moment), which is not considered in the current experiment

Run "nnbet_training.py" to train/create an NN-BET model
	Considerations:
		1. Before running the code, set the control variables existing in "ann_inp.py": 
			1-1. lay1: number of nodes in the first hidden layer
			1-2. lay2: number of nodes in the second hidden layer
			1-3. n_epochs: number of epochs for training the model
			1-4. batch_size: batch size for training the model
			1-5. lr: learning rate for training the model
		2. The main data matrix "var_mat" will be automatically imported from "ann_inp.py".
		3. There is a variable in the code named "TRAIN_MODEL" that controls the training process:
			3-1. Set "TRAIN_MODEL=False" to skip the training so that any previously trained model may be used. The model's location is: ".\PINN_models\name of the model.pth".
			3-2. Set "TRAIN_MODEL=True" to train a new model. The model will be saved to the location: ".\PINN_models\name of the model.pth".
		4. There is a variable in the code named "save_data" that controls saving the results of validation (test set):
			4-1. Set "save_data=0" to skip saving the results.
			4-2. Set "save_data=1" to save the results.




---------- Figure 10. Predicted thrust and torque for axial flight conditions including hover, climb, and descent ----------
Run "run_axial.py" to generate axial flight verification results
	Considerations:
		1. There is a variable named "n_points" in the code that controls the number of the comparing data points. This variable can be adjusted arbitrarily.
		2. The resulted figures will be saved into "figures" folder that is located in the main folder.


---------- Figure 11. Predicted dimensional forces and moments for forward flight conditions with different tilt angles (top:tilt=0◦, middle: b. tilt=10◦, and bottom: c. tilt=20◦) ----------
Run "run_forward_0deg.py" to generate forward flight with 0 degree rotor tilt verification results
Run "run_forward_10deg.py" to generate forward flight with 10 degree rotor tilt verification results
Run "run_forward_20deg.py" to generate forward flight with 20 degree rotor tilt verification results
	Considerations:
		1. There is a variable named "n_points" in the codes that controls the number of the comparing data points. This variable can be adjusted arbitrarily.
		2. The resulted figures will be saved into "figures" folder that is located in the main folder.


Other File Description:
	1. "AMP.py" contains the following classes and functions:
		1-1. "Rotor" class that contains rotor configurations
		1-2. "opParams" class contains rotor operating conditions
		1-3. "fn_interp" function provide airfoil aerodynamic coefficient interpolation 
		1-4. "bemt_edgewise" function gives rotor-generated loads using the BEMT model
		1-5. "nnbet_v8" function gives rotor-generated loads using the NN-BET model
	2. "ann_inp.py" provides:
		2-1. The main training and test data matrix named "var_mat"
		2-2. The hyperparameters of the NN model
	3. "data_gen.py" runs the BEMT-based simulations using samples existing in "var_mat"
	4. "functions.py" contains the following functions:
		4-1. "export_data" function saves the generated dataset resulted from BEMT/NN-BET to "npz" files  
		4-2. "import_data" function calls the saved dataset resulted from BEMT/NN-BET as python arrays
		4-3. "save_model_pinn" saves the trained NN-BET model as a "pth" file that may be called for further usage
		4-4. "call_model_pinn" calls/loads the saved NN-BET model from the designed location
	5. "inputs.py" contains the following functions:
		5-1. "define_rotor" function defines rotor configurations based on the structure defined in "Rotor" class existing in "AMP.py"
		5-2. "define_define_op_params" function defines rotor's operating conditions based on the structure defined in "opParams" class existing in "AMP.py"
	6. "pinn_model" contains "Lambda0Predictor" class that is the NN structure of the NN-BET model. This NN model is supposed to predict lambda0 (mean inflow) that will be used by BET structure to calculate the loads
	7. "set_global" contains all required coefficients and conversions used in the whole project
	8. "User_module" contains the following functions:
		8-1. "airfoil_table" function provides the required airfoil aerodynamic fingerprint (AoA, Cl, Cd, cm) using linear interpolation
		8-2. "find_twist_linear" function calculates the blade's pitch vector in each radial location
		8-3. "find_chord_linear" function calculates the blade's chord width vector in each radial location


	

	
		


	
		

