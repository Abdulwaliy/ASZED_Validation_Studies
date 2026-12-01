LMUS gets highest performance with 0.5 threshold and all data (no trim higher fres)



D:\anaconda3\python.exe "F:\0.GitHub\pyDMD_schizo\pySchizo 6 Acc + AUC\LMSU 0.3\classifier-All.py" 
Console output is being logged to: classifier-All_LOG.txt
Started at: 2025-08-09 07:50:39
============================================================
Enhanced Residual Network v2 - ACCURACY OPTIMIZED (with AUC tie-breaking)
Using threshold: 0.5 for all evaluations
============================================================
Loaded features/all_features.npz: using unscaled 'X' ((1092, 168))
Dataset: 1092 samples, 168 features
Class distribution: [507 585]

============================================================
FOLD 1/10
============================================================

Model input dim: 168, number of classes: 2

Training fold 1 (selecting best model by accuracy, then AUC)...
Epoch 1/300
31/31 [==============================] - ETA: 0s - loss: 0.8969 - accuracy: 0.5530 - auc: 0.5833
Epoch 1: accuracy improved from -inf to 0.7091, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 13s 105ms/step - loss: 0.8969 - accuracy: 0.5530 - auc: 0.5833 - val_loss: 0.8474 - val_accuracy: 0.7091 - val_auc: 0.7865 - lr: 0.0010
Epoch 2/300
30/31 [============================>.] - ETA: 0s - loss: 0.8004 - accuracy: 0.6635 - auc: 0.7216
Epoch 2: accuracy improved from 0.7091 to 0.7455, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.7968 - accuracy: 0.6680 - auc: 0.7278 - val_loss: 0.7925 - val_accuracy: 0.7455 - val_auc: 0.8692 - lr: 9.9901e-04
Epoch 3/300
31/31 [==============================] - ETA: 0s - loss: 0.7669 - accuracy: 0.7088 - auc: 0.7726
Epoch 3: accuracy improved from 0.7455 to 0.7545, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.7669 - accuracy: 0.7088 - auc: 0.7726 - val_loss: 0.7492 - val_accuracy: 0.7545 - val_auc: 0.9166 - lr: 9.9606e-04
Epoch 4/300
30/31 [============================>.] - ETA: 0s - loss: 0.6985 - accuracy: 0.7719 - auc: 0.8548
Epoch 4: accuracy improved from 0.7545 to 0.7818, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.6962 - accuracy: 0.7719 - auc: 0.8574 - val_loss: 0.7014 - val_accuracy: 0.7818 - val_auc: 0.9463 - lr: 9.9114e-04
Epoch 5/300
30/31 [============================>.] - ETA: 0s - loss: 0.6593 - accuracy: 0.8198 - auc: 0.8910
Epoch 5: accuracy improved from 0.7818 to 0.8273, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.6595 - accuracy: 0.8198 - auc: 0.8910 - val_loss: 0.6291 - val_accuracy: 0.8273 - val_auc: 0.9623 - lr: 9.8429e-04
Epoch 6/300
31/31 [==============================] - ETA: 0s - loss: 0.5894 - accuracy: 0.8585 - auc: 0.9316
Epoch 6: accuracy improved from 0.8273 to 0.8818, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.5894 - accuracy: 0.8585 - auc: 0.9316 - val_loss: 0.5574 - val_accuracy: 0.8818 - val_auc: 0.9767 - lr: 9.7553e-04
Epoch 7/300
31/31 [==============================] - ETA: 0s - loss: 0.5407 - accuracy: 0.9033 - auc: 0.9574
Epoch 7: accuracy improved from 0.8818 to 0.9182, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.5407 - accuracy: 0.9033 - auc: 0.9574 - val_loss: 0.4943 - val_accuracy: 0.9182 - val_auc: 0.9840 - lr: 9.6489e-04
Epoch 8/300
31/31 [==============================] - ETA: 0s - loss: 0.5035 - accuracy: 0.9063 - auc: 0.9682
Epoch 8: accuracy improved from 0.9182 to 0.9273, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 52ms/step - loss: 0.5035 - accuracy: 0.9063 - auc: 0.9682 - val_loss: 0.4644 - val_accuracy: 0.9273 - val_auc: 0.9877 - lr: 9.5242e-04
Epoch 9/300
31/31 [==============================] - 1s 48ms/step - loss: 0.4824 - accuracy: 0.9297 - auc: 0.9718 - val_loss: 0.4388 - val_accuracy: 0.9273 - val_auc: 0.9864 - lr: 9.3816e-04
Epoch 10/300
31/31 [==============================] - ETA: 0s - loss: 0.4399 - accuracy: 0.9430 - auc: 0.9856
Epoch 10: accuracy improved from 0.9273 to 0.9364, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 55ms/step - loss: 0.4399 - accuracy: 0.9430 - auc: 0.9856 - val_loss: 0.4219 - val_accuracy: 0.9364 - val_auc: 0.9864 - lr: 9.2217e-04
Epoch 11/300
31/31 [==============================] - ETA: 0s - loss: 0.4344 - accuracy: 0.9481 - auc: 0.9848
Epoch 11: accuracy improved from 0.9364 to 0.9545, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 55ms/step - loss: 0.4344 - accuracy: 0.9481 - auc: 0.9848 - val_loss: 0.4049 - val_accuracy: 0.9545 - val_auc: 0.9884 - lr: 9.0452e-04
Epoch 12/300
31/31 [==============================] - 1s 48ms/step - loss: 0.4210 - accuracy: 0.9511 - auc: 0.9866 - val_loss: 0.4167 - val_accuracy: 0.9364 - val_auc: 0.9912 - lr: 8.8527e-04
Epoch 13/300
31/31 [==============================] - 2s 50ms/step - loss: 0.4029 - accuracy: 0.9613 - auc: 0.9926 - val_loss: 0.4066 - val_accuracy: 0.9455 - val_auc: 0.9932 - lr: 8.6450e-04
Epoch 14/300
31/31 [==============================] - 1s 47ms/step - loss: 0.4017 - accuracy: 0.9613 - auc: 0.9891 - val_loss: 0.4435 - val_accuracy: 0.9182 - val_auc: 0.9852 - lr: 8.4229e-04
Epoch 15/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3820 - accuracy: 0.9745 - auc: 0.9928 - val_loss: 0.4094 - val_accuracy: 0.9455 - val_auc: 0.9925 - lr: 8.1873e-04
Epoch 16/300
30/31 [============================>.] - ETA: 0s - loss: 0.3942 - accuracy: 0.9594 - auc: 0.9905
Epoch 16: AUC improved from 0.9884 to 0.9940 at same accuracy 0.9545, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 57ms/step - loss: 0.3935 - accuracy: 0.9593 - auc: 0.9907 - val_loss: 0.3870 - val_accuracy: 0.9545 - val_auc: 0.9940 - lr: 7.9391e-04
Epoch 17/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3762 - accuracy: 0.9735 - auc: 0.9936 - val_loss: 0.4264 - val_accuracy: 0.9273 - val_auc: 0.9924 - lr: 7.6794e-04
Epoch 18/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3814 - accuracy: 0.9695 - auc: 0.9913 - val_loss: 0.4114 - val_accuracy: 0.9545 - val_auc: 0.9914 - lr: 7.4090e-04
Epoch 19/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3697 - accuracy: 0.9715 - auc: 0.9939 - val_loss: 0.3916 - val_accuracy: 0.9545 - val_auc: 0.9937 - lr: 7.1292e-04
Epoch 20/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3664 - accuracy: 0.9735 - auc: 0.9949 - val_loss: 0.4056 - val_accuracy: 0.9455 - val_auc: 0.9932 - lr: 6.8409e-04
Epoch 21/300
30/31 [============================>.] - ETA: 0s - loss: 0.3666 - accuracy: 0.9760 - auc: 0.9946
Epoch 21: accuracy improved from 0.9545 to 0.9636, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 56ms/step - loss: 0.3672 - accuracy: 0.9756 - auc: 0.9946 - val_loss: 0.3703 - val_accuracy: 0.9636 - val_auc: 0.9950 - lr: 6.5454e-04
Epoch 22/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3484 - accuracy: 0.9827 - auc: 0.9979 - val_loss: 0.4507 - val_accuracy: 0.9091 - val_auc: 0.9852 - lr: 6.2438e-04
Epoch 23/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3416 - accuracy: 0.9827 - auc: 0.9980 - val_loss: 0.3831 - val_accuracy: 0.9636 - val_auc: 0.9930 - lr: 5.9373e-04
Epoch 24/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3622 - accuracy: 0.9766 - auc: 0.9938 - val_loss: 0.3967 - val_accuracy: 0.9545 - val_auc: 0.9953 - lr: 5.6271e-04
Epoch 25/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3434 - accuracy: 0.9847 - auc: 0.9975 - val_loss: 0.4022 - val_accuracy: 0.9455 - val_auc: 0.9920 - lr: 5.3144e-04
Epoch 26/300
31/31 [==============================] - ETA: 0s - loss: 0.3341 - accuracy: 0.9919 - auc: 0.9987
Epoch 26: accuracy improved from 0.9636 to 0.9727, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 57ms/step - loss: 0.3341 - accuracy: 0.9919 - auc: 0.9987 - val_loss: 0.3694 - val_accuracy: 0.9727 - val_auc: 0.9960 - lr: 5.0005e-04
Epoch 27/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3391 - accuracy: 0.9868 - auc: 0.9975 - val_loss: 0.3794 - val_accuracy: 0.9545 - val_auc: 0.9957 - lr: 4.6866e-04
Epoch 28/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3392 - accuracy: 0.9837 - auc: 0.9986 - val_loss: 0.3667 - val_accuracy: 0.9727 - val_auc: 0.9957 - lr: 4.3739e-04
Epoch 29/300
31/31 [==============================] - ETA: 0s - loss: 0.3361 - accuracy: 0.9898 - auc: 0.9976
Epoch 29: AUC improved from 0.9960 to 0.9967 at same accuracy 0.9727, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 55ms/step - loss: 0.3361 - accuracy: 0.9898 - auc: 0.9976 - val_loss: 0.3617 - val_accuracy: 0.9727 - val_auc: 0.9967 - lr: 4.0637e-04
Epoch 30/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3449 - accuracy: 0.9817 - auc: 0.9964 - val_loss: 0.3770 - val_accuracy: 0.9636 - val_auc: 0.9960 - lr: 3.7572e-04
Epoch 31/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3375 - accuracy: 0.9857 - auc: 0.9969 - val_loss: 0.3642 - val_accuracy: 0.9727 - val_auc: 0.9957 - lr: 3.4556e-04
Epoch 32/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3296 - accuracy: 0.9898 - auc: 0.9992 - val_loss: 0.3584 - val_accuracy: 0.9636 - val_auc: 0.9977 - lr: 3.1601e-04
Epoch 33/300
31/31 [==============================] - 2s 52ms/step - loss: 0.3388 - accuracy: 0.9868 - auc: 0.9970 - val_loss: 0.3553 - val_accuracy: 0.9636 - val_auc: 0.9975 - lr: 2.8718e-04
Epoch 34/300
31/31 [==============================] - ETA: 0s - loss: 0.3259 - accuracy: 0.9898 - auc: 0.9991
Epoch 34: AUC improved from 0.9967 to 0.9972 at same accuracy 0.9727, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 54ms/step - loss: 0.3259 - accuracy: 0.9898 - auc: 0.9991 - val_loss: 0.3578 - val_accuracy: 0.9727 - val_auc: 0.9972 - lr: 2.5920e-04
Epoch 35/300
31/31 [==============================] - ETA: 0s - loss: 0.3549 - accuracy: 0.9796 - auc: 0.9927
Epoch 35: AUC improved from 0.9972 to 0.9977 at same accuracy 0.9727, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 52ms/step - loss: 0.3549 - accuracy: 0.9796 - auc: 0.9927 - val_loss: 0.3555 - val_accuracy: 0.9727 - val_auc: 0.9977 - lr: 2.3216e-04
Epoch 36/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3210 - accuracy: 0.9919 - auc: 0.9996 - val_loss: 0.3577 - val_accuracy: 0.9727 - val_auc: 0.9970 - lr: 2.0619e-04
Epoch 37/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3243 - accuracy: 0.9919 - auc: 0.9997 - val_loss: 0.3612 - val_accuracy: 0.9727 - val_auc: 0.9963 - lr: 1.8137e-04
Epoch 38/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3369 - accuracy: 0.9868 - auc: 0.9965 - val_loss: 0.3564 - val_accuracy: 0.9636 - val_auc: 0.9965 - lr: 1.5781e-04
Epoch 39/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3438 - accuracy: 0.9776 - auc: 0.9961 - val_loss: 0.3542 - val_accuracy: 0.9727 - val_auc: 0.9960 - lr: 1.3560e-04
Epoch 40/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3207 - accuracy: 0.9939 - auc: 0.9996 - val_loss: 0.3512 - val_accuracy: 0.9727 - val_auc: 0.9958 - lr: 1.1483e-04
Epoch 41/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3282 - accuracy: 0.9868 - auc: 0.9989 - val_loss: 0.3518 - val_accuracy: 0.9727 - val_auc: 0.9963 - lr: 9.5582e-05
Epoch 42/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3186 - accuracy: 0.9949 - auc: 0.9996 - val_loss: 0.3533 - val_accuracy: 0.9727 - val_auc: 0.9963 - lr: 7.7928e-05
Epoch 43/300
31/31 [==============================] - 2s 52ms/step - loss: 0.3196 - accuracy: 0.9908 - auc: 0.9998 - val_loss: 0.3541 - val_accuracy: 0.9727 - val_auc: 0.9957 - lr: 6.1940e-05
Epoch 44/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3192 - accuracy: 0.9939 - auc: 0.9997 - val_loss: 0.3532 - val_accuracy: 0.9727 - val_auc: 0.9960 - lr: 4.7682e-05
Epoch 45/300
31/31 [==============================] - 2s 52ms/step - loss: 0.3196 - accuracy: 0.9908 - auc: 0.9996 - val_loss: 0.3524 - val_accuracy: 0.9727 - val_auc: 0.9962 - lr: 3.5208e-05
Epoch 46/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3349 - accuracy: 0.9878 - auc: 0.9954 - val_loss: 0.3544 - val_accuracy: 0.9727 - val_auc: 0.9960 - lr: 2.4569e-05
Epoch 47/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3120 - accuracy: 0.9969 - auc: 0.9999 - val_loss: 0.3554 - val_accuracy: 0.9727 - val_auc: 0.9960 - lr: 1.5807e-05
Epoch 48/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3161 - accuracy: 0.9959 - auc: 1.0000 - val_loss: 0.3556 - val_accuracy: 0.9727 - val_auc: 0.9960 - lr: 8.9555e-06
Epoch 49/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3157 - accuracy: 0.9959 - auc: 0.9998 - val_loss: 0.3557 - val_accuracy: 0.9727 - val_auc: 0.9960 - lr: 4.0423e-06
Epoch 50/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3188 - accuracy: 0.9939 - auc: 0.9990 - val_loss: 0.3556 - val_accuracy: 0.9727 - val_auc: 0.9960 - lr: 1.0865e-06
Epoch 51/300
30/31 [============================>.] - ETA: 0s - loss: 0.3537 - accuracy: 0.9771 - auc: 0.9940
Epoch 51: AUC improved from 0.9977 to 0.9980 at same accuracy 0.9727, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 55ms/step - loss: 0.3534 - accuracy: 0.9776 - auc: 0.9941 - val_loss: 0.3472 - val_accuracy: 0.9727 - val_auc: 0.9980 - lr: 0.0010
Epoch 52/300
30/31 [============================>.] - ETA: 0s - loss: 0.3425 - accuracy: 0.9802 - auc: 0.9965
Epoch 52: accuracy improved from 0.9727 to 0.9909, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 57ms/step - loss: 0.3426 - accuracy: 0.9796 - auc: 0.9966 - val_loss: 0.3102 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 9.9901e-04
Epoch 53/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3676 - accuracy: 0.9705 - auc: 0.9907 - val_loss: 0.4140 - val_accuracy: 0.9455 - val_auc: 0.9934 - lr: 9.9606e-04
Epoch 54/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3640 - accuracy: 0.9695 - auc: 0.9907 - val_loss: 0.3662 - val_accuracy: 0.9727 - val_auc: 0.9968 - lr: 9.9114e-04
Epoch 55/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3428 - accuracy: 0.9776 - auc: 0.9964 - val_loss: 0.3606 - val_accuracy: 0.9636 - val_auc: 0.9947 - lr: 9.8429e-04
Epoch 56/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3435 - accuracy: 0.9766 - auc: 0.9958 - val_loss: 0.3400 - val_accuracy: 0.9727 - val_auc: 0.9983 - lr: 9.7553e-04
Epoch 57/300
31/31 [==============================] - 2s 53ms/step - loss: 0.3586 - accuracy: 0.9735 - auc: 0.9913 - val_loss: 0.3401 - val_accuracy: 0.9727 - val_auc: 0.9972 - lr: 9.6489e-04
Epoch 58/300
31/31 [==============================] - ETA: 0s - loss: 0.3226 - accuracy: 0.9878 - auc: 0.9984
Epoch 58: AUC improved from 0.9997 to 1.0000 at same accuracy 0.9909, saving model to models/ALL_fold1_best.h5
31/31 [==============================] - 2s 55ms/step - loss: 0.3226 - accuracy: 0.9878 - auc: 0.9984 - val_loss: 0.3108 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 9.5242e-04
Epoch 59/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3433 - accuracy: 0.9766 - auc: 0.9942 - val_loss: 0.3407 - val_accuracy: 0.9727 - val_auc: 0.9953 - lr: 9.3816e-04
Epoch 60/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3319 - accuracy: 0.9837 - auc: 0.9963 - val_loss: 0.3605 - val_accuracy: 0.9727 - val_auc: 0.9922 - lr: 9.2217e-04
Epoch 61/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3243 - accuracy: 0.9827 - auc: 0.9972 - val_loss: 0.3446 - val_accuracy: 0.9727 - val_auc: 0.9940 - lr: 9.0452e-04
Epoch 62/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3104 - accuracy: 0.9919 - auc: 0.9980 - val_loss: 0.3276 - val_accuracy: 0.9636 - val_auc: 0.9987 - lr: 8.8527e-04
Epoch 63/300
31/31 [==============================] - 2s 52ms/step - loss: 0.3286 - accuracy: 0.9807 - auc: 0.9957 - val_loss: 0.3048 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 8.6450e-04
Epoch 64/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3145 - accuracy: 0.9847 - auc: 0.9984 - val_loss: 0.3394 - val_accuracy: 0.9727 - val_auc: 0.9962 - lr: 8.4229e-04
Epoch 65/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3229 - accuracy: 0.9837 - auc: 0.9951 - val_loss: 0.3314 - val_accuracy: 0.9636 - val_auc: 0.9990 - lr: 8.1873e-04
Epoch 66/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3163 - accuracy: 0.9857 - auc: 0.9970 - val_loss: 0.3065 - val_accuracy: 0.9818 - val_auc: 1.0000 - lr: 7.9391e-04
Epoch 67/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3270 - accuracy: 0.9817 - auc: 0.9953 - val_loss: 0.3040 - val_accuracy: 0.9909 - val_auc: 0.9983 - lr: 7.6794e-04
Epoch 68/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3155 - accuracy: 0.9868 - auc: 0.9957 - val_loss: 0.3140 - val_accuracy: 0.9818 - val_auc: 0.9987 - lr: 7.4090e-04
Epoch 69/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3056 - accuracy: 0.9919 - auc: 0.9984 - val_loss: 0.3199 - val_accuracy: 0.9818 - val_auc: 0.9987 - lr: 7.1292e-04
Epoch 70/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3025 - accuracy: 0.9908 - auc: 0.9982 - val_loss: 0.3030 - val_accuracy: 0.9818 - val_auc: 0.9983 - lr: 6.8409e-04
Epoch 71/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3217 - accuracy: 0.9776 - auc: 0.9966 - val_loss: 0.3312 - val_accuracy: 0.9727 - val_auc: 0.9952 - lr: 6.5454e-04
Epoch 72/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3098 - accuracy: 0.9847 - auc: 0.9976 - val_loss: 0.3291 - val_accuracy: 0.9636 - val_auc: 0.9978 - lr: 6.2438e-04
Epoch 73/300
31/31 [==============================] - 2s 50ms/step - loss: 0.2958 - accuracy: 0.9929 - auc: 0.9994 - val_loss: 0.3294 - val_accuracy: 0.9636 - val_auc: 0.9978 - lr: 5.9373e-04
Epoch 74/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2898 - accuracy: 0.9949 - auc: 0.9994 - val_loss: 0.3051 - val_accuracy: 0.9818 - val_auc: 0.9982 - lr: 5.6271e-04
Epoch 75/300
31/31 [==============================] - 2s 49ms/step - loss: 0.2822 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.3031 - val_accuracy: 0.9909 - val_auc: 0.9987 - lr: 5.3144e-04
Epoch 76/300
31/31 [==============================] - 2s 50ms/step - loss: 0.2820 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.3166 - val_accuracy: 0.9727 - val_auc: 0.9980 - lr: 5.0005e-04
Epoch 77/300
31/31 [==============================] - 2s 51ms/step - loss: 0.2907 - accuracy: 0.9949 - auc: 0.9984 - val_loss: 0.3034 - val_accuracy: 0.9818 - val_auc: 0.9987 - lr: 4.6866e-04
Epoch 78/300
31/31 [==============================] - 2s 52ms/step - loss: 0.2911 - accuracy: 0.9929 - auc: 0.9993 - val_loss: 0.3058 - val_accuracy: 0.9818 - val_auc: 0.9978 - lr: 4.3739e-04
Epoch 79/300
31/31 [==============================] - 2s 51ms/step - loss: 0.2932 - accuracy: 0.9908 - auc: 0.9992 - val_loss: 0.2978 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 4.0637e-04
Epoch 80/300
31/31 [==============================] - 2s 51ms/step - loss: 0.2833 - accuracy: 0.9959 - auc: 0.9997 - val_loss: 0.3048 - val_accuracy: 0.9818 - val_auc: 0.9987 - lr: 3.7572e-04
Epoch 81/300
31/31 [==============================] - 2s 51ms/step - loss: 0.2773 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.3053 - val_accuracy: 0.9818 - val_auc: 0.9987 - lr: 3.4556e-04
Epoch 82/300
31/31 [==============================] - 2s 49ms/step - loss: 0.2812 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.3034 - val_accuracy: 0.9818 - val_auc: 0.9990 - lr: 3.1601e-04
Epoch 83/300
31/31 [==============================] - 2s 52ms/step - loss: 0.2790 - accuracy: 0.9980 - auc: 0.9999 - val_loss: 0.2957 - val_accuracy: 0.9818 - val_auc: 0.9990 - lr: 2.8718e-04
Epoch 84/300
31/31 [==============================] - 2s 53ms/step - loss: 0.2810 - accuracy: 0.9969 - auc: 0.9997 - val_loss: 0.3000 - val_accuracy: 0.9727 - val_auc: 0.9987 - lr: 2.5920e-04
Epoch 85/300
31/31 [==============================] - 2s 49ms/step - loss: 0.2782 - accuracy: 0.9939 - auc: 0.9999 - val_loss: 0.3080 - val_accuracy: 0.9727 - val_auc: 0.9983 - lr: 2.3216e-04
Epoch 86/300
31/31 [==============================] - 2s 55ms/step - loss: 0.2854 - accuracy: 0.9959 - auc: 0.9984 - val_loss: 0.2917 - val_accuracy: 0.9909 - val_auc: 0.9987 - lr: 2.0619e-04
Epoch 87/300
31/31 [==============================] - 2s 52ms/step - loss: 0.2835 - accuracy: 0.9939 - auc: 0.9987 - val_loss: 0.2898 - val_accuracy: 0.9909 - val_auc: 0.9995 - lr: 1.8137e-04
Epoch 88/300
31/31 [==============================] - 2s 52ms/step - loss: 0.2743 - accuracy: 0.9969 - auc: 0.9999 - val_loss: 0.2864 - val_accuracy: 0.9909 - val_auc: 0.9995 - lr: 1.5781e-04
Epoch 89/300
31/31 [==============================] - 2s 53ms/step - loss: 0.2754 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.2847 - val_accuracy: 0.9909 - val_auc: 0.9995 - lr: 1.3560e-04
Epoch 90/300
31/31 [==============================] - 2s 50ms/step - loss: 0.2764 - accuracy: 0.9969 - auc: 0.9998 - val_loss: 0.2855 - val_accuracy: 0.9909 - val_auc: 0.9995 - lr: 1.1483e-04
Epoch 91/300
31/31 [==============================] - 2s 52ms/step - loss: 0.2770 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.2866 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 9.5582e-05
Epoch 92/300
31/31 [==============================] - 2s 52ms/step - loss: 0.2752 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2868 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 7.7928e-05
Epoch 93/300
31/31 [==============================] - 2s 50ms/step - loss: 0.2768 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.2873 - val_accuracy: 0.9818 - val_auc: 0.9997 - lr: 6.1940e-05
Epoch 94/300
31/31 [==============================] - 2s 51ms/step - loss: 0.2776 - accuracy: 0.9959 - auc: 0.9994 - val_loss: 0.2862 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 4.7682e-05
Epoch 95/300
31/31 [==============================] - 2s 53ms/step - loss: 0.2717 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2863 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 3.5208e-05
Epoch 96/300
31/31 [==============================] - 2s 52ms/step - loss: 0.2759 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2871 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 2.4569e-05
Epoch 97/300
31/31 [==============================] - 2s 53ms/step - loss: 0.2809 - accuracy: 0.9929 - auc: 0.9999 - val_loss: 0.2871 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 1.5807e-05
Epoch 98/300
31/31 [==============================] - 2s 52ms/step - loss: 0.2816 - accuracy: 0.9959 - auc: 0.9983 - val_loss: 0.2875 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 8.9555e-06
Epoch 99/300
31/31 [==============================] - 2s 54ms/step - loss: 0.2714 - accuracy: 1.0000 - auc: 1.0000 - val_loss: 0.2876 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 4.0423e-06
Epoch 100/300
31/31 [==============================] - 2s 56ms/step - loss: 0.2768 - accuracy: 0.9959 - auc: 0.9997 - val_loss: 0.2878 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 1.0865e-06
Epoch 101/300
31/31 [==============================] - 2s 52ms/step - loss: 0.2777 - accuracy: 0.9959 - auc: 0.9996 - val_loss: 0.3034 - val_accuracy: 0.9727 - val_auc: 0.9993 - lr: 0.0010
Epoch 102/300
31/31 [==============================] - 2s 53ms/step - loss: 0.2692 - accuracy: 0.9990 - auc: 0.9998 - val_loss: 0.2879 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 9.9901e-04
Epoch 103/300
31/31 [==============================] - 2s 53ms/step - loss: 0.2970 - accuracy: 0.9837 - auc: 0.9967 - val_loss: 0.3466 - val_accuracy: 0.9636 - val_auc: 0.9968 - lr: 9.9606e-04
Epoch 104/300
31/31 [==============================] - 2s 55ms/step - loss: 0.3316 - accuracy: 0.9715 - auc: 0.9852 - val_loss: 0.3615 - val_accuracy: 0.9636 - val_auc: 0.9937 - lr: 9.9114e-04
Epoch 105/300
31/31 [==============================] - 2s 54ms/step - loss: 0.3113 - accuracy: 0.9745 - auc: 0.9940 - val_loss: 0.3306 - val_accuracy: 0.9727 - val_auc: 0.9912 - lr: 9.8429e-04
Epoch 106/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3033 - accuracy: 0.9766 - auc: 0.9972 - val_loss: 0.3978 - val_accuracy: 0.9364 - val_auc: 0.9912 - lr: 9.7553e-04
Epoch 107/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3070 - accuracy: 0.9776 - auc: 0.9944 - val_loss: 0.2772 - val_accuracy: 0.9727 - val_auc: 0.9993 - lr: 9.6489e-04
Epoch 108/300
31/31 [==============================] - ETA: 0s - loss: 0.2828 - accuracy: 0.9878 - auc: 0.9984
Epoch 108: accuracy improved from 0.9909 to 1.0000, saving model to models/ALL_fold1_best.h5

*** ACHIEVED 100% VALIDATION ACCURACY AT EPOCH 108 WITH AUC 1.0000! ***

31/31 [==============================] - 2s 64ms/step - loss: 0.2828 - accuracy: 0.9878 - auc: 0.9984 - val_loss: 0.2522 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 9.5242e-04
Epoch 109/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2759 - accuracy: 0.9908 - auc: 0.9988 - val_loss: 0.2708 - val_accuracy: 0.9909 - val_auc: 0.9992 - lr: 9.3816e-04
Epoch 110/300
31/31 [==============================] - 2s 55ms/step - loss: 0.2706 - accuracy: 0.9919 - auc: 0.9996 - val_loss: 0.2782 - val_accuracy: 0.9909 - val_auc: 0.9972 - lr: 9.2217e-04
Epoch 111/300
31/31 [==============================] - 2s 52ms/step - loss: 0.2776 - accuracy: 0.9888 - auc: 0.9969 - val_loss: 0.3487 - val_accuracy: 0.9364 - val_auc: 0.9939 - lr: 9.0452e-04
Epoch 112/300
31/31 [==============================] - 2s 54ms/step - loss: 0.2715 - accuracy: 0.9959 - auc: 0.9972 - val_loss: 0.3224 - val_accuracy: 0.9636 - val_auc: 0.9952 - lr: 8.8527e-04
Epoch 113/300
31/31 [==============================] - 2s 52ms/step - loss: 0.2729 - accuracy: 0.9919 - auc: 0.9979 - val_loss: 0.3389 - val_accuracy: 0.9455 - val_auc: 0.9960 - lr: 8.6450e-04
Epoch 114/300
31/31 [==============================] - 2s 49ms/step - loss: 0.2650 - accuracy: 0.9929 - auc: 0.9994 - val_loss: 0.3102 - val_accuracy: 0.9545 - val_auc: 0.9967 - lr: 8.4229e-04
Epoch 115/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2706 - accuracy: 0.9898 - auc: 0.9988 - val_loss: 0.3343 - val_accuracy: 0.9636 - val_auc: 0.9965 - lr: 8.1873e-04
Epoch 116/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2637 - accuracy: 0.9908 - auc: 0.9988 - val_loss: 0.3102 - val_accuracy: 0.9727 - val_auc: 0.9972 - lr: 7.9391e-04
Epoch 117/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2688 - accuracy: 0.9878 - auc: 0.9974 - val_loss: 0.2826 - val_accuracy: 0.9727 - val_auc: 0.9995 - lr: 7.6794e-04
Epoch 118/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2665 - accuracy: 0.9929 - auc: 0.9975 - val_loss: 0.2727 - val_accuracy: 0.9727 - val_auc: 0.9993 - lr: 7.4090e-04
Epoch 119/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2575 - accuracy: 0.9929 - auc: 0.9995 - val_loss: 0.2687 - val_accuracy: 0.9818 - val_auc: 0.9988 - lr: 7.1292e-04
Epoch 120/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2647 - accuracy: 0.9919 - auc: 0.9981 - val_loss: 0.2533 - val_accuracy: 0.9818 - val_auc: 0.9997 - lr: 6.8409e-04
Epoch 121/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2495 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2604 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 6.5454e-04
Epoch 122/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2502 - accuracy: 0.9980 - auc: 0.9999 - val_loss: 0.2412 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 6.2438e-04
Epoch 123/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2573 - accuracy: 0.9939 - auc: 0.9986 - val_loss: 0.2877 - val_accuracy: 0.9727 - val_auc: 0.9978 - lr: 5.9373e-04
Epoch 124/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2642 - accuracy: 0.9919 - auc: 0.9963 - val_loss: 0.2980 - val_accuracy: 0.9727 - val_auc: 0.9977 - lr: 5.6271e-04
Epoch 125/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2593 - accuracy: 0.9919 - auc: 0.9973 - val_loss: 0.2804 - val_accuracy: 0.9818 - val_auc: 0.9983 - lr: 5.3144e-04
Epoch 126/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2525 - accuracy: 0.9929 - auc: 0.9984 - val_loss: 0.2834 - val_accuracy: 0.9727 - val_auc: 0.9993 - lr: 5.0005e-04
Epoch 127/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2483 - accuracy: 0.9959 - auc: 0.9998 - val_loss: 0.2601 - val_accuracy: 0.9818 - val_auc: 0.9990 - lr: 4.6866e-04
Epoch 128/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2476 - accuracy: 0.9949 - auc: 0.9995 - val_loss: 0.2578 - val_accuracy: 0.9727 - val_auc: 0.9990 - lr: 4.3739e-04
Epoch 129/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2391 - accuracy: 0.9990 - auc: 0.9999 - val_loss: 0.2583 - val_accuracy: 0.9818 - val_auc: 0.9997 - lr: 4.0637e-04
Epoch 130/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2474 - accuracy: 0.9959 - auc: 0.9993 - val_loss: 0.2638 - val_accuracy: 0.9727 - val_auc: 0.9993 - lr: 3.7572e-04
Epoch 131/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2491 - accuracy: 0.9939 - auc: 0.9990 - val_loss: 0.2769 - val_accuracy: 0.9727 - val_auc: 0.9988 - lr: 3.4556e-04
Epoch 132/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2404 - accuracy: 0.9980 - auc: 0.9999 - val_loss: 0.2609 - val_accuracy: 0.9727 - val_auc: 0.9990 - lr: 3.1601e-04
Epoch 133/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2430 - accuracy: 0.9969 - auc: 0.9996 - val_loss: 0.2557 - val_accuracy: 0.9818 - val_auc: 0.9987 - lr: 2.8718e-04
Epoch 134/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2364 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2566 - val_accuracy: 0.9818 - val_auc: 0.9990 - lr: 2.5920e-04
Epoch 135/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2372 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2641 - val_accuracy: 0.9727 - val_auc: 0.9990 - lr: 2.3216e-04
Epoch 136/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2329 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2627 - val_accuracy: 0.9727 - val_auc: 0.9988 - lr: 2.0619e-04
Epoch 137/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2390 - accuracy: 0.9980 - auc: 0.9999 - val_loss: 0.2667 - val_accuracy: 0.9727 - val_auc: 0.9987 - lr: 1.8137e-04
Epoch 138/300
31/31 [==============================] - 1s 41ms/step - loss: 0.2425 - accuracy: 0.9959 - auc: 0.9997 - val_loss: 0.2587 - val_accuracy: 0.9818 - val_auc: 0.9990 - lr: 1.5781e-04
Epoch 139/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2435 - accuracy: 0.9939 - auc: 0.9986 - val_loss: 0.2638 - val_accuracy: 0.9727 - val_auc: 0.9987 - lr: 1.3560e-04
Epoch 140/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2332 - accuracy: 1.0000 - auc: 1.0000 - val_loss: 0.2657 - val_accuracy: 0.9727 - val_auc: 0.9987 - lr: 1.1483e-04
Epoch 141/300
31/31 [==============================] - 1s 41ms/step - loss: 0.2397 - accuracy: 0.9959 - auc: 0.9997 - val_loss: 0.2636 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 9.5582e-05
Epoch 142/300
30/31 [============================>.] - ETA: 0s - loss: 0.2383 - accuracy: 0.9969 - auc: 0.9998
Epoch 142: ReduceLROnPlateau reducing learning rate to 3.8964128179941326e-05.
31/31 [==============================] - 1s 42ms/step - loss: 0.2383 - accuracy: 0.9969 - auc: 0.9998 - val_loss: 0.2558 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 7.7928e-05
Epoch 143/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2328 - accuracy: 1.0000 - auc: 1.0000 - val_loss: 0.2558 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 6.1940e-05
Epoch 144/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2327 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.2571 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 4.7682e-05
Epoch 145/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2365 - accuracy: 0.9969 - auc: 0.9999 - val_loss: 0.2600 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 3.5208e-05
Epoch 146/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2374 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.2606 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 2.4569e-05
Epoch 147/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2334 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2609 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 1.5807e-05
Epoch 148/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2352 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2606 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 8.9555e-06
Epoch 149/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2339 - accuracy: 1.0000 - auc: 1.0000 - val_loss: 0.2608 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 4.0423e-06
Epoch 150/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2378 - accuracy: 0.9959 - auc: 0.9997 - val_loss: 0.2607 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 1.0865e-06
Epoch 151/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2538 - accuracy: 0.9908 - auc: 0.9960 - val_loss: 0.3115 - val_accuracy: 0.9636 - val_auc: 0.9952 - lr: 0.0010
Epoch 152/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2503 - accuracy: 0.9908 - auc: 0.9981 - val_loss: 0.2781 - val_accuracy: 0.9636 - val_auc: 0.9975 - lr: 9.9901e-04
Epoch 153/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2428 - accuracy: 0.9919 - auc: 0.9986 - val_loss: 0.2714 - val_accuracy: 0.9818 - val_auc: 0.9978 - lr: 9.9606e-04
Epoch 154/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2517 - accuracy: 0.9888 - auc: 0.9970 - val_loss: 0.3070 - val_accuracy: 0.9636 - val_auc: 0.9958 - lr: 9.9114e-04
Epoch 155/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2511 - accuracy: 0.9878 - auc: 0.9975 - val_loss: 0.2969 - val_accuracy: 0.9636 - val_auc: 0.9968 - lr: 9.8429e-04
Epoch 156/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2537 - accuracy: 0.9857 - auc: 0.9980 - val_loss: 0.2818 - val_accuracy: 0.9727 - val_auc: 0.9970 - lr: 9.7553e-04
Epoch 157/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2431 - accuracy: 0.9919 - auc: 0.9996 - val_loss: 0.2778 - val_accuracy: 0.9727 - val_auc: 0.9985 - lr: 9.6489e-04
Epoch 158/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2480 - accuracy: 0.9898 - auc: 0.9980 - val_loss: 0.2792 - val_accuracy: 0.9727 - val_auc: 0.9990 - lr: 9.5242e-04
Epoch 159/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2338 - accuracy: 0.9959 - auc: 0.9987 - val_loss: 0.2522 - val_accuracy: 0.9818 - val_auc: 0.9982 - lr: 9.3816e-04
Epoch 160/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2460 - accuracy: 0.9898 - auc: 0.9980 - val_loss: 0.2964 - val_accuracy: 0.9636 - val_auc: 0.9968 - lr: 9.2217e-04
Epoch 161/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2411 - accuracy: 0.9929 - auc: 0.9978 - val_loss: 0.2760 - val_accuracy: 0.9727 - val_auc: 0.9980 - lr: 9.0452e-04
Epoch 162/300
31/31 [==============================] - ETA: 0s - loss: 0.2257 - accuracy: 0.9980 - auc: 1.0000
Epoch 162: ReduceLROnPlateau reducing learning rate to 0.000442634045612067.
31/31 [==============================] - 1s 42ms/step - loss: 0.2257 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2621 - val_accuracy: 0.9636 - val_auc: 0.9982 - lr: 8.8527e-04
Epoch 163/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2259 - accuracy: 0.9959 - auc: 0.9999 - val_loss: 0.2612 - val_accuracy: 0.9727 - val_auc: 0.9987 - lr: 8.6450e-04
Epoch 164/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2202 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2571 - val_accuracy: 0.9727 - val_auc: 0.9987 - lr: 8.4229e-04
Epoch 165/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2400 - accuracy: 0.9908 - auc: 0.9967 - val_loss: 0.2848 - val_accuracy: 0.9636 - val_auc: 0.9975 - lr: 8.1873e-04
Epoch 166/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2323 - accuracy: 0.9919 - auc: 0.9989 - val_loss: 0.2659 - val_accuracy: 0.9636 - val_auc: 0.9982 - lr: 7.9391e-04
Epoch 167/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2288 - accuracy: 0.9898 - auc: 0.9998 - val_loss: 0.2438 - val_accuracy: 0.9727 - val_auc: 0.9983 - lr: 7.6794e-04
Epoch 168/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2214 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2210 - val_accuracy: 0.9818 - val_auc: 0.9993 - lr: 7.4090e-04
Epoch 168: early stopping

Restoring best model from epoch 108 with accuracy 1.0000 and AUC 1.0000

--- Fold 1 Results (threshold=0.5) ---
**ACCURACY: 1.0000**
AUC: 1.0000
Sensitivity (Recall): 1.0000
Precision: 1.0000
F1-Score: 1.0000
Specificity: 1.0000

*** NEW BEST FOLD: Fold 1 with accuracy 1.0000 and AUC 1.0000 ***

*** ACHIEVED 100% ACCURACY ON FOLD 1! ***

============================================================
FOLD 2/10
============================================================

Training fold 2 (selecting best model by accuracy, then AUC)...
Epoch 1/300
30/31 [============================>.] - ETA: 0s - loss: 0.9759 - accuracy: 0.5844 - auc: 0.5854
Epoch 1: accuracy improved from -inf to 0.7364, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 10s 76ms/step - loss: 0.9746 - accuracy: 0.5866 - auc: 0.5870 - val_loss: 0.7719 - val_accuracy: 0.7364 - val_auc: 0.8627 - lr: 0.0010
Epoch 2/300
31/31 [==============================] - ETA: 0s - loss: 0.7889 - accuracy: 0.6843 - auc: 0.7531
Epoch 2: accuracy improved from 0.7364 to 0.8091, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 46ms/step - loss: 0.7889 - accuracy: 0.6843 - auc: 0.7531 - val_loss: 0.7084 - val_accuracy: 0.8091 - val_auc: 0.8913 - lr: 9.9901e-04
Epoch 3/300
30/31 [============================>.] - ETA: 0s - loss: 0.7467 - accuracy: 0.7312 - auc: 0.7958
Epoch 3: accuracy improved from 0.8091 to 0.8455, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 2s 67ms/step - loss: 0.7485 - accuracy: 0.7281 - auc: 0.7941 - val_loss: 0.6625 - val_accuracy: 0.8455 - val_auc: 0.9207 - lr: 9.9606e-04
Epoch 4/300
31/31 [==============================] - ETA: 0s - loss: 0.7128 - accuracy: 0.7464 - auc: 0.8297
Epoch 4: accuracy improved from 0.8455 to 0.8545, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 2s 66ms/step - loss: 0.7128 - accuracy: 0.7464 - auc: 0.8297 - val_loss: 0.6137 - val_accuracy: 0.8545 - val_auc: 0.9520 - lr: 9.9114e-04
Epoch 5/300
30/31 [============================>.] - ETA: 0s - loss: 0.6403 - accuracy: 0.8104 - auc: 0.9002
Epoch 5: accuracy improved from 0.8545 to 0.8636, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.6399 - accuracy: 0.8106 - auc: 0.9002 - val_loss: 0.5758 - val_accuracy: 0.8636 - val_auc: 0.9671 - lr: 9.8429e-04
Epoch 6/300
31/31 [==============================] - ETA: 0s - loss: 0.6096 - accuracy: 0.8432 - auc: 0.9190
Epoch 6: accuracy improved from 0.8636 to 0.8818, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.6096 - accuracy: 0.8432 - auc: 0.9190 - val_loss: 0.5341 - val_accuracy: 0.8818 - val_auc: 0.9734 - lr: 9.7553e-04
Epoch 7/300
31/31 [==============================] - ETA: 0s - loss: 0.5798 - accuracy: 0.8493 - auc: 0.9333
Epoch 7: accuracy improved from 0.8818 to 0.9000, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.5798 - accuracy: 0.8493 - auc: 0.9333 - val_loss: 0.4986 - val_accuracy: 0.9000 - val_auc: 0.9796 - lr: 9.6489e-04
Epoch 8/300
31/31 [==============================] - ETA: 0s - loss: 0.5364 - accuracy: 0.8788 - auc: 0.9560
Epoch 8: accuracy improved from 0.9000 to 0.9182, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.5364 - accuracy: 0.8788 - auc: 0.9560 - val_loss: 0.4655 - val_accuracy: 0.9182 - val_auc: 0.9862 - lr: 9.5242e-04
Epoch 9/300
31/31 [==============================] - ETA: 0s - loss: 0.4898 - accuracy: 0.9206 - auc: 0.9746
Epoch 9: accuracy improved from 0.9182 to 0.9273, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.4898 - accuracy: 0.9206 - auc: 0.9746 - val_loss: 0.4489 - val_accuracy: 0.9273 - val_auc: 0.9884 - lr: 9.3816e-04
Epoch 10/300
30/31 [============================>.] - ETA: 0s - loss: 0.4802 - accuracy: 0.9219 - auc: 0.9730
Epoch 10: accuracy improved from 0.9273 to 0.9364, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.4793 - accuracy: 0.9226 - auc: 0.9735 - val_loss: 0.4066 - val_accuracy: 0.9364 - val_auc: 0.9940 - lr: 9.2217e-04
Epoch 11/300
31/31 [==============================] - ETA: 0s - loss: 0.4614 - accuracy: 0.9328 - auc: 0.9778
Epoch 11: accuracy improved from 0.9364 to 0.9636, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.4614 - accuracy: 0.9328 - auc: 0.9778 - val_loss: 0.3941 - val_accuracy: 0.9636 - val_auc: 0.9960 - lr: 9.0452e-04
Epoch 12/300
31/31 [==============================] - 1s 43ms/step - loss: 0.4414 - accuracy: 0.9379 - auc: 0.9821 - val_loss: 0.4000 - val_accuracy: 0.9455 - val_auc: 0.9945 - lr: 8.8527e-04
Epoch 13/300
31/31 [==============================] - 1s 42ms/step - loss: 0.4270 - accuracy: 0.9470 - auc: 0.9851 - val_loss: 0.3806 - val_accuracy: 0.9545 - val_auc: 0.9968 - lr: 8.6450e-04
Epoch 14/300
30/31 [============================>.] - ETA: 0s - loss: 0.4183 - accuracy: 0.9604 - auc: 0.9869
Epoch 14: AUC improved from 0.9960 to 0.9963 at same accuracy 0.9636, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.4173 - accuracy: 0.9603 - auc: 0.9872 - val_loss: 0.3719 - val_accuracy: 0.9636 - val_auc: 0.9963 - lr: 8.4229e-04
Epoch 15/300
31/31 [==============================] - 1s 43ms/step - loss: 0.4178 - accuracy: 0.9511 - auc: 0.9871 - val_loss: 0.3793 - val_accuracy: 0.9455 - val_auc: 0.9962 - lr: 8.1873e-04
Epoch 16/300
30/31 [============================>.] - ETA: 0s - loss: 0.3915 - accuracy: 0.9719 - auc: 0.9930
Epoch 16: AUC improved from 0.9963 to 0.9967 at same accuracy 0.9636, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.3915 - accuracy: 0.9715 - auc: 0.9930 - val_loss: 0.3642 - val_accuracy: 0.9636 - val_auc: 0.9967 - lr: 7.9391e-04
Epoch 17/300
31/31 [==============================] - ETA: 0s - loss: 0.3830 - accuracy: 0.9725 - auc: 0.9947
Epoch 17: accuracy improved from 0.9636 to 0.9727, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.3830 - accuracy: 0.9725 - auc: 0.9947 - val_loss: 0.3488 - val_accuracy: 0.9727 - val_auc: 0.9985 - lr: 7.6794e-04
Epoch 18/300
31/31 [==============================] - 1s 42ms/step - loss: 0.4040 - accuracy: 0.9552 - auc: 0.9878 - val_loss: 0.3690 - val_accuracy: 0.9636 - val_auc: 0.9980 - lr: 7.4090e-04
Epoch 19/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3702 - accuracy: 0.9745 - auc: 0.9971 - val_loss: 0.3727 - val_accuracy: 0.9545 - val_auc: 0.9987 - lr: 7.1292e-04
Epoch 20/300
31/31 [==============================] - ETA: 0s - loss: 0.3830 - accuracy: 0.9684 - auc: 0.9922
Epoch 20: accuracy improved from 0.9727 to 0.9818, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.3830 - accuracy: 0.9684 - auc: 0.9922 - val_loss: 0.3424 - val_accuracy: 0.9818 - val_auc: 0.9987 - lr: 6.8409e-04
Epoch 21/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3497 - accuracy: 0.9837 - auc: 0.9978 - val_loss: 0.3528 - val_accuracy: 0.9636 - val_auc: 1.0000 - lr: 6.5454e-04
Epoch 22/300
31/31 [==============================] - ETA: 0s - loss: 0.3536 - accuracy: 0.9857 - auc: 0.9975
Epoch 22: AUC improved from 0.9987 to 1.0000 at same accuracy 0.9818, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 1s 46ms/step - loss: 0.3536 - accuracy: 0.9857 - auc: 0.9975 - val_loss: 0.3344 - val_accuracy: 0.9818 - val_auc: 1.0000 - lr: 6.2438e-04
Epoch 23/300
31/31 [==============================] - 1s 41ms/step - loss: 0.3645 - accuracy: 0.9756 - auc: 0.9951 - val_loss: 0.3581 - val_accuracy: 0.9727 - val_auc: 0.9973 - lr: 5.9373e-04
Epoch 24/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3676 - accuracy: 0.9725 - auc: 0.9946 - val_loss: 0.3465 - val_accuracy: 0.9818 - val_auc: 0.9975 - lr: 5.6271e-04
Epoch 25/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3569 - accuracy: 0.9786 - auc: 0.9967 - val_loss: 0.3443 - val_accuracy: 0.9727 - val_auc: 0.9980 - lr: 5.3144e-04
Epoch 26/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3480 - accuracy: 0.9857 - auc: 0.9982 - val_loss: 0.3202 - val_accuracy: 0.9818 - val_auc: 1.0000 - lr: 5.0005e-04
Epoch 27/300
30/31 [============================>.] - ETA: 0s - loss: 0.3842 - accuracy: 0.9615 - auc: 0.9891
Epoch 27: accuracy improved from 0.9818 to 0.9909, saving model to models/ALL_fold2_best.h5
31/31 [==============================] - 2s 62ms/step - loss: 0.3837 - accuracy: 0.9623 - auc: 0.9892 - val_loss: 0.3159 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 4.6866e-04
Epoch 28/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3596 - accuracy: 0.9807 - auc: 0.9953 - val_loss: 0.3530 - val_accuracy: 0.9727 - val_auc: 0.9977 - lr: 4.3739e-04
Epoch 29/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3530 - accuracy: 0.9837 - auc: 0.9963 - val_loss: 0.3379 - val_accuracy: 0.9818 - val_auc: 0.9983 - lr: 4.0637e-04
Epoch 30/300
30/31 [============================>.] - ETA: 0s - loss: 0.3565 - accuracy: 0.9760 - auc: 0.9965
Epoch 30: accuracy improved from 0.9909 to 1.0000, saving model to models/ALL_fold2_best.h5

*** ACHIEVED 100% VALIDATION ACCURACY AT EPOCH 30 WITH AUC 1.0000! ***

31/31 [==============================] - 1s 49ms/step - loss: 0.3559 - accuracy: 0.9766 - auc: 0.9965 - val_loss: 0.3097 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 3.7572e-04
Epoch 31/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3490 - accuracy: 0.9817 - auc: 0.9972 - val_loss: 0.3523 - val_accuracy: 0.9727 - val_auc: 0.9980 - lr: 3.4556e-04
Epoch 32/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3370 - accuracy: 0.9908 - auc: 0.9986 - val_loss: 0.3535 - val_accuracy: 0.9636 - val_auc: 0.9980 - lr: 3.1601e-04
Epoch 33/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3238 - accuracy: 0.9949 - auc: 0.9999 - val_loss: 0.3490 - val_accuracy: 0.9636 - val_auc: 0.9978 - lr: 2.8718e-04
Epoch 34/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3451 - accuracy: 0.9857 - auc: 0.9971 - val_loss: 0.3362 - val_accuracy: 0.9818 - val_auc: 0.9983 - lr: 2.5920e-04
Epoch 35/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3324 - accuracy: 0.9898 - auc: 0.9993 - val_loss: 0.3267 - val_accuracy: 0.9818 - val_auc: 0.9990 - lr: 2.3216e-04
Epoch 36/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3351 - accuracy: 0.9898 - auc: 0.9979 - val_loss: 0.3295 - val_accuracy: 0.9818 - val_auc: 0.9997 - lr: 2.0619e-04
Epoch 37/300
31/31 [==============================] - 1s 41ms/step - loss: 0.3397 - accuracy: 0.9857 - auc: 0.9987 - val_loss: 0.3252 - val_accuracy: 0.9909 - val_auc: 0.9993 - lr: 1.8137e-04
Epoch 38/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3372 - accuracy: 0.9857 - auc: 0.9985 - val_loss: 0.3244 - val_accuracy: 0.9909 - val_auc: 0.9993 - lr: 1.5781e-04
Epoch 39/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3380 - accuracy: 0.9837 - auc: 0.9983 - val_loss: 0.3205 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 1.3560e-04
Epoch 40/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3433 - accuracy: 0.9857 - auc: 0.9966 - val_loss: 0.3207 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 1.1483e-04
Epoch 41/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3364 - accuracy: 0.9888 - auc: 0.9974 - val_loss: 0.3244 - val_accuracy: 0.9818 - val_auc: 0.9997 - lr: 9.5582e-05
Epoch 42/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3270 - accuracy: 0.9929 - auc: 0.9992 - val_loss: 0.3213 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 7.7928e-05
Epoch 43/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3602 - accuracy: 0.9756 - auc: 0.9932 - val_loss: 0.3182 - val_accuracy: 0.9909 - val_auc: 0.9998 - lr: 6.1940e-05
Epoch 44/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3605 - accuracy: 0.9776 - auc: 0.9923 - val_loss: 0.3161 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 4.7682e-05
Epoch 45/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3194 - accuracy: 0.9949 - auc: 0.9997 - val_loss: 0.3159 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 3.5208e-05
Epoch 46/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3359 - accuracy: 0.9878 - auc: 0.9986 - val_loss: 0.3176 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 2.4569e-05
Epoch 47/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3286 - accuracy: 0.9857 - auc: 0.9990 - val_loss: 0.3170 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 1.5807e-05
Epoch 48/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3226 - accuracy: 0.9919 - auc: 0.9998 - val_loss: 0.3172 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 8.9555e-06
Epoch 49/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3463 - accuracy: 0.9817 - auc: 0.9961 - val_loss: 0.3171 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 4.0423e-06
Epoch 50/300
30/31 [============================>.] - ETA: 0s - loss: 0.3352 - accuracy: 0.9875 - auc: 0.9985
Epoch 50: ReduceLROnPlateau reducing learning rate to 5.432685838968609e-07.
31/31 [==============================] - 2s 49ms/step - loss: 0.3358 - accuracy: 0.9868 - auc: 0.9985 - val_loss: 0.3169 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 1.0865e-06
Epoch 51/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3333 - accuracy: 0.9898 - auc: 0.9975 - val_loss: 0.3228 - val_accuracy: 0.9909 - val_auc: 0.9993 - lr: 0.0010
Epoch 52/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3280 - accuracy: 0.9919 - auc: 0.9987 - val_loss: 0.3239 - val_accuracy: 0.9909 - val_auc: 0.9982 - lr: 9.9901e-04
Epoch 53/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3412 - accuracy: 0.9827 - auc: 0.9963 - val_loss: 0.3783 - val_accuracy: 0.9636 - val_auc: 0.9935 - lr: 9.9606e-04
Epoch 54/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3461 - accuracy: 0.9786 - auc: 0.9947 - val_loss: 0.3786 - val_accuracy: 0.9636 - val_auc: 0.9978 - lr: 9.9114e-04
Epoch 55/300
31/31 [==============================] - 2s 48ms/step - loss: 0.3816 - accuracy: 0.9633 - auc: 0.9894 - val_loss: 0.3270 - val_accuracy: 0.9818 - val_auc: 0.9987 - lr: 9.8429e-04
Epoch 56/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3762 - accuracy: 0.9593 - auc: 0.9917 - val_loss: 0.3278 - val_accuracy: 0.9818 - val_auc: 0.9987 - lr: 9.7553e-04
Epoch 57/300
31/31 [==============================] - 2s 53ms/step - loss: 0.3599 - accuracy: 0.9725 - auc: 0.9928 - val_loss: 0.3117 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 9.6489e-04
Epoch 58/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3621 - accuracy: 0.9705 - auc: 0.9925 - val_loss: 0.3317 - val_accuracy: 0.9818 - val_auc: 0.9990 - lr: 9.5242e-04
Epoch 59/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3432 - accuracy: 0.9776 - auc: 0.9959 - val_loss: 0.3637 - val_accuracy: 0.9727 - val_auc: 0.9937 - lr: 9.3816e-04
Epoch 60/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3540 - accuracy: 0.9705 - auc: 0.9943 - val_loss: 0.3176 - val_accuracy: 0.9909 - val_auc: 0.9987 - lr: 9.2217e-04
Epoch 61/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3318 - accuracy: 0.9807 - auc: 0.9980 - val_loss: 0.3475 - val_accuracy: 0.9636 - val_auc: 0.9980 - lr: 9.0452e-04
Epoch 62/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3410 - accuracy: 0.9776 - auc: 0.9944 - val_loss: 0.3156 - val_accuracy: 0.9909 - val_auc: 0.9960 - lr: 8.8527e-04
Epoch 63/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3097 - accuracy: 0.9939 - auc: 0.9996 - val_loss: 0.3014 - val_accuracy: 0.9909 - val_auc: 0.9998 - lr: 8.6450e-04
Epoch 64/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3219 - accuracy: 0.9878 - auc: 0.9984 - val_loss: 0.3036 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 8.4229e-04
Epoch 65/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3148 - accuracy: 0.9898 - auc: 0.9988 - val_loss: 0.2890 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 8.1873e-04
Epoch 66/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3209 - accuracy: 0.9847 - auc: 0.9978 - val_loss: 0.3041 - val_accuracy: 0.9909 - val_auc: 0.9993 - lr: 7.9391e-04
Epoch 67/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3375 - accuracy: 0.9827 - auc: 0.9924 - val_loss: 0.2869 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 7.6794e-04
Epoch 68/300
31/31 [==============================] - 2s 52ms/step - loss: 0.3310 - accuracy: 0.9766 - auc: 0.9953 - val_loss: 0.3104 - val_accuracy: 0.9818 - val_auc: 0.9992 - lr: 7.4090e-04
Epoch 69/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3183 - accuracy: 0.9878 - auc: 0.9979 - val_loss: 0.2941 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 7.1292e-04
Epoch 70/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3053 - accuracy: 0.9919 - auc: 0.9995 - val_loss: 0.2910 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 6.8409e-04
Epoch 71/300
31/31 [==============================] - ETA: 0s - loss: 0.3113 - accuracy: 0.9857 - auc: 0.9984
Epoch 71: AUC improved from 1.0000 to 1.0000 at same accuracy 1.0000, saving model to models/ALL_fold2_best.h5

*** ACHIEVED 100% VALIDATION ACCURACY AT EPOCH 71 WITH AUC 1.0000! ***

31/31 [==============================] - 2s 55ms/step - loss: 0.3113 - accuracy: 0.9857 - auc: 0.9984 - val_loss: 0.2800 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 6.5454e-04
Epoch 72/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3011 - accuracy: 0.9929 - auc: 0.9992 - val_loss: 0.2978 - val_accuracy: 0.9909 - val_auc: 0.9993 - lr: 6.2438e-04
Epoch 73/300
31/31 [==============================] - 1s 48ms/step - loss: 0.2967 - accuracy: 0.9969 - auc: 0.9975 - val_loss: 0.2962 - val_accuracy: 0.9909 - val_auc: 0.9993 - lr: 5.9373e-04
Epoch 74/300
31/31 [==============================] - 2s 51ms/step - loss: 0.2951 - accuracy: 0.9969 - auc: 0.9988 - val_loss: 0.2928 - val_accuracy: 0.9909 - val_auc: 0.9997 - lr: 5.6271e-04
Epoch 75/300
31/31 [==============================] - 2s 54ms/step - loss: 0.3029 - accuracy: 0.9919 - auc: 0.9989 - val_loss: 0.2744 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 5.3144e-04
Epoch 76/300
31/31 [==============================] - 2s 53ms/step - loss: 0.2995 - accuracy: 0.9949 - auc: 0.9990 - val_loss: 0.2736 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 5.0005e-04
Epoch 77/300
31/31 [==============================] - 2s 53ms/step - loss: 0.2966 - accuracy: 0.9939 - auc: 0.9991 - val_loss: 0.2873 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 4.6866e-04
Epoch 78/300
31/31 [==============================] - 2s 53ms/step - loss: 0.2871 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2688 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 4.3739e-04
Epoch 79/300
31/31 [==============================] - 2s 54ms/step - loss: 0.2889 - accuracy: 0.9969 - auc: 0.9987 - val_loss: 0.2895 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 4.0637e-04
Epoch 80/300
31/31 [==============================] - 2s 54ms/step - loss: 0.2929 - accuracy: 0.9939 - auc: 0.9987 - val_loss: 0.2677 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 3.7572e-04
Epoch 81/300
31/31 [==============================] - 2s 54ms/step - loss: 0.2933 - accuracy: 0.9929 - auc: 0.9988 - val_loss: 0.2664 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 3.4556e-04
Epoch 82/300
31/31 [==============================] - 2s 54ms/step - loss: 0.2867 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.2668 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 3.1601e-04
Epoch 83/300
31/31 [==============================] - 2s 54ms/step - loss: 0.2870 - accuracy: 0.9939 - auc: 0.9999 - val_loss: 0.2668 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 2.8718e-04
Epoch 84/300
31/31 [==============================] - 2s 55ms/step - loss: 0.2859 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.2678 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 2.5920e-04
Epoch 85/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2877 - accuracy: 0.9949 - auc: 0.9999 - val_loss: 0.2756 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 2.3216e-04
Epoch 86/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2801 - accuracy: 1.0000 - auc: 1.0000 - val_loss: 0.2784 - val_accuracy: 0.9909 - val_auc: 1.0000 - lr: 2.0619e-04
Epoch 87/300
31/31 [==============================] - 1s 47ms/step - loss: 0.2864 - accuracy: 0.9959 - auc: 0.9998 - val_loss: 0.2644 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 1.8137e-04
Epoch 88/300
31/31 [==============================] - 2s 49ms/step - loss: 0.2859 - accuracy: 0.9959 - auc: 0.9998 - val_loss: 0.2640 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 1.5781e-04
Epoch 89/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2807 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2637 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 1.3560e-04
Epoch 90/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2794 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2635 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 1.1483e-04
Epoch 90: early stopping

Restoring best model from epoch 71 with accuracy 1.0000 and AUC 1.0000

--- Fold 2 Results (threshold=0.5) ---
**ACCURACY: 1.0000**
AUC: 1.0000
Sensitivity (Recall): 1.0000
Precision: 1.0000
F1-Score: 1.0000
Specificity: 1.0000

*** ACHIEVED 100% ACCURACY ON FOLD 2! ***

============================================================
FOLD 3/10
============================================================

Training fold 3 (selecting best model by accuracy, then AUC)...
Epoch 1/300
31/31 [==============================] - ETA: 0s - loss: 0.9486 - accuracy: 0.5453 - auc: 0.5685
Epoch 1: accuracy improved from -inf to 0.5596, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 12s 95ms/step - loss: 0.9486 - accuracy: 0.5453 - auc: 0.5685 - val_loss: 0.8594 - val_accuracy: 0.5596 - val_auc: 0.6334 - lr: 0.0010
Epoch 2/300
30/31 [============================>.] - ETA: 0s - loss: 0.8144 - accuracy: 0.6573 - auc: 0.7149
Epoch 2: accuracy improved from 0.5596 to 0.6330, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 55ms/step - loss: 0.8154 - accuracy: 0.6551 - auc: 0.7126 - val_loss: 0.8233 - val_accuracy: 0.6330 - val_auc: 0.7140 - lr: 9.9901e-04
Epoch 3/300
30/31 [============================>.] - ETA: 0s - loss: 0.7747 - accuracy: 0.6958 - auc: 0.7711
Epoch 3: accuracy improved from 0.6330 to 0.6881, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 59ms/step - loss: 0.7736 - accuracy: 0.6958 - auc: 0.7719 - val_loss: 0.7890 - val_accuracy: 0.6881 - val_auc: 0.7671 - lr: 9.9606e-04
Epoch 4/300
31/31 [==============================] - ETA: 0s - loss: 0.7141 - accuracy: 0.7589 - auc: 0.8325
Epoch 4: accuracy improved from 0.6881 to 0.7615, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 59ms/step - loss: 0.7141 - accuracy: 0.7589 - auc: 0.8325 - val_loss: 0.7317 - val_accuracy: 0.7615 - val_auc: 0.8475 - lr: 9.9114e-04
Epoch 5/300
31/31 [==============================] - ETA: 0s - loss: 0.6480 - accuracy: 0.7976 - auc: 0.8893
Epoch 5: accuracy improved from 0.7615 to 0.7982, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 56ms/step - loss: 0.6480 - accuracy: 0.7976 - auc: 0.8893 - val_loss: 0.6854 - val_accuracy: 0.7982 - val_auc: 0.8856 - lr: 9.8429e-04
Epoch 6/300
31/31 [==============================] - ETA: 0s - loss: 0.6050 - accuracy: 0.8281 - auc: 0.9188
Epoch 6: accuracy improved from 0.7982 to 0.8349, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 61ms/step - loss: 0.6050 - accuracy: 0.8281 - auc: 0.9188 - val_loss: 0.6365 - val_accuracy: 0.8349 - val_auc: 0.9157 - lr: 9.7553e-04
Epoch 7/300
31/31 [==============================] - ETA: 0s - loss: 0.5609 - accuracy: 0.8779 - auc: 0.9463
Epoch 7: accuracy improved from 0.8349 to 0.8440, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 60ms/step - loss: 0.5609 - accuracy: 0.8779 - auc: 0.9463 - val_loss: 0.5690 - val_accuracy: 0.8440 - val_auc: 0.9456 - lr: 9.6489e-04
Epoch 8/300
30/31 [============================>.] - ETA: 0s - loss: 0.5319 - accuracy: 0.9042 - auc: 0.9573
Epoch 8: accuracy improved from 0.8440 to 0.8807, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 58ms/step - loss: 0.5305 - accuracy: 0.9054 - auc: 0.9581 - val_loss: 0.5157 - val_accuracy: 0.8807 - val_auc: 0.9669 - lr: 9.5242e-04
Epoch 9/300
30/31 [============================>.] - ETA: 0s - loss: 0.5124 - accuracy: 0.8979 - auc: 0.9626
Epoch 9: accuracy improved from 0.8807 to 0.8899, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 61ms/step - loss: 0.5102 - accuracy: 0.9003 - auc: 0.9636 - val_loss: 0.4882 - val_accuracy: 0.8899 - val_auc: 0.9740 - lr: 9.3816e-04
Epoch 10/300
31/31 [==============================] - 2s 52ms/step - loss: 0.4883 - accuracy: 0.9217 - auc: 0.9692 - val_loss: 0.4741 - val_accuracy: 0.8716 - val_auc: 0.9726 - lr: 9.2217e-04
Epoch 11/300
31/31 [==============================] - ETA: 0s - loss: 0.4574 - accuracy: 0.9308 - auc: 0.9801
Epoch 11: accuracy improved from 0.8899 to 0.8991, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 64ms/step - loss: 0.4574 - accuracy: 0.9308 - auc: 0.9801 - val_loss: 0.4627 - val_accuracy: 0.8991 - val_auc: 0.9767 - lr: 9.0452e-04
Epoch 12/300
31/31 [==============================] - ETA: 0s - loss: 0.4271 - accuracy: 0.9542 - auc: 0.9867
Epoch 12: accuracy improved from 0.8991 to 0.9174, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 66ms/step - loss: 0.4271 - accuracy: 0.9542 - auc: 0.9867 - val_loss: 0.4243 - val_accuracy: 0.9174 - val_auc: 0.9866 - lr: 8.8527e-04
Epoch 13/300
31/31 [==============================] - ETA: 0s - loss: 0.4121 - accuracy: 0.9624 - auc: 0.9901
Epoch 13: accuracy improved from 0.9174 to 0.9450, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 71ms/step - loss: 0.4121 - accuracy: 0.9624 - auc: 0.9901 - val_loss: 0.4205 - val_accuracy: 0.9450 - val_auc: 0.9866 - lr: 8.6450e-04
Epoch 14/300
31/31 [==============================] - 2s 60ms/step - loss: 0.4111 - accuracy: 0.9573 - auc: 0.9898 - val_loss: 0.4208 - val_accuracy: 0.9266 - val_auc: 0.9866 - lr: 8.4229e-04
Epoch 15/300
31/31 [==============================] - 2s 59ms/step - loss: 0.4191 - accuracy: 0.9502 - auc: 0.9856 - val_loss: 0.4421 - val_accuracy: 0.9083 - val_auc: 0.9844 - lr: 8.1873e-04
Epoch 16/300
30/31 [============================>.] - ETA: 0s - loss: 0.4063 - accuracy: 0.9500 - auc: 0.9897
Epoch 16: accuracy improved from 0.9450 to 0.9541, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 59ms/step - loss: 0.4059 - accuracy: 0.9502 - auc: 0.9898 - val_loss: 0.3968 - val_accuracy: 0.9541 - val_auc: 0.9909 - lr: 7.9391e-04
Epoch 17/300
31/31 [==============================] - 2s 69ms/step - loss: 0.3778 - accuracy: 0.9725 - auc: 0.9948 - val_loss: 0.4440 - val_accuracy: 0.9358 - val_auc: 0.9819 - lr: 7.6794e-04
Epoch 18/300
31/31 [==============================] - ETA: 0s - loss: 0.3767 - accuracy: 0.9685 - auc: 0.9950
Epoch 18: AUC improved from 0.9909 to 0.9937 at same accuracy 0.9541, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 61ms/step - loss: 0.3767 - accuracy: 0.9685 - auc: 0.9950 - val_loss: 0.3926 - val_accuracy: 0.9541 - val_auc: 0.9937 - lr: 7.4090e-04
Epoch 19/300
31/31 [==============================] - ETA: 0s - loss: 0.3752 - accuracy: 0.9725 - auc: 0.9932
Epoch 19: accuracy improved from 0.9541 to 0.9633, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 61ms/step - loss: 0.3752 - accuracy: 0.9725 - auc: 0.9932 - val_loss: 0.3733 - val_accuracy: 0.9633 - val_auc: 0.9949 - lr: 7.1292e-04
Epoch 20/300
31/31 [==============================] - 2s 63ms/step - loss: 0.3608 - accuracy: 0.9807 - auc: 0.9971 - val_loss: 0.3930 - val_accuracy: 0.9541 - val_auc: 0.9924 - lr: 6.8409e-04
Epoch 21/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3632 - accuracy: 0.9807 - auc: 0.9960 - val_loss: 0.3877 - val_accuracy: 0.9450 - val_auc: 0.9927 - lr: 6.5454e-04
Epoch 22/300
31/31 [==============================] - 2s 55ms/step - loss: 0.3663 - accuracy: 0.9776 - auc: 0.9946 - val_loss: 0.4162 - val_accuracy: 0.9358 - val_auc: 0.9877 - lr: 6.2438e-04
Epoch 23/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3655 - accuracy: 0.9715 - auc: 0.9959 - val_loss: 0.3762 - val_accuracy: 0.9541 - val_auc: 0.9959 - lr: 5.9373e-04
Epoch 24/300
30/31 [============================>.] - ETA: 0s - loss: 0.3380 - accuracy: 0.9917 - auc: 0.9996
Epoch 24: AUC improved from 0.9949 to 0.9951 at same accuracy 0.9633, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 55ms/step - loss: 0.3374 - accuracy: 0.9919 - auc: 0.9996 - val_loss: 0.3788 - val_accuracy: 0.9633 - val_auc: 0.9951 - lr: 5.6271e-04
Epoch 25/300
31/31 [==============================] - 2s 65ms/step - loss: 0.3541 - accuracy: 0.9776 - auc: 0.9974 - val_loss: 0.4084 - val_accuracy: 0.9541 - val_auc: 0.9904 - lr: 5.3144e-04
Epoch 26/300
31/31 [==============================] - 2s 65ms/step - loss: 0.3707 - accuracy: 0.9756 - auc: 0.9939 - val_loss: 0.4021 - val_accuracy: 0.9541 - val_auc: 0.9929 - lr: 5.0005e-04
Epoch 27/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3545 - accuracy: 0.9776 - auc: 0.9975 - val_loss: 0.3735 - val_accuracy: 0.9633 - val_auc: 0.9934 - lr: 4.6866e-04
Epoch 28/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3480 - accuracy: 0.9827 - auc: 0.9981 - val_loss: 0.3744 - val_accuracy: 0.9633 - val_auc: 0.9944 - lr: 4.3739e-04
Epoch 29/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3470 - accuracy: 0.9888 - auc: 0.9969 - val_loss: 0.3773 - val_accuracy: 0.9541 - val_auc: 0.9943 - lr: 4.0637e-04
Epoch 30/300
31/31 [==============================] - ETA: 0s - loss: 0.3325 - accuracy: 0.9929 - auc: 0.9991
Epoch 30: accuracy improved from 0.9633 to 0.9725, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 64ms/step - loss: 0.3325 - accuracy: 0.9929 - auc: 0.9991 - val_loss: 0.3629 - val_accuracy: 0.9725 - val_auc: 0.9961 - lr: 3.7572e-04
Epoch 31/300
31/31 [==============================] - ETA: 0s - loss: 0.3443 - accuracy: 0.9868 - auc: 0.9969
Epoch 31: AUC improved from 0.9961 to 0.9966 at same accuracy 0.9725, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 57ms/step - loss: 0.3443 - accuracy: 0.9868 - auc: 0.9969 - val_loss: 0.3508 - val_accuracy: 0.9725 - val_auc: 0.9966 - lr: 3.4556e-04
Epoch 32/300
31/31 [==============================] - 2s 52ms/step - loss: 0.3502 - accuracy: 0.9827 - auc: 0.9962 - val_loss: 0.3666 - val_accuracy: 0.9725 - val_auc: 0.9948 - lr: 3.1601e-04
Epoch 33/300
31/31 [==============================] - 2s 52ms/step - loss: 0.3319 - accuracy: 0.9929 - auc: 0.9990 - val_loss: 0.3594 - val_accuracy: 0.9725 - val_auc: 0.9958 - lr: 2.8718e-04
Epoch 34/300
31/31 [==============================] - ETA: 0s - loss: 0.3378 - accuracy: 0.9868 - auc: 0.9975
Epoch 34: accuracy improved from 0.9725 to 0.9817, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 73ms/step - loss: 0.3378 - accuracy: 0.9868 - auc: 0.9975 - val_loss: 0.3547 - val_accuracy: 0.9817 - val_auc: 0.9959 - lr: 2.5920e-04
Epoch 35/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3383 - accuracy: 0.9847 - auc: 0.9986 - val_loss: 0.3556 - val_accuracy: 0.9725 - val_auc: 0.9961 - lr: 2.3216e-04
Epoch 36/300
31/31 [==============================] - 2s 52ms/step - loss: 0.3340 - accuracy: 0.9847 - auc: 0.9991 - val_loss: 0.3661 - val_accuracy: 0.9725 - val_auc: 0.9953 - lr: 2.0619e-04
Epoch 37/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3328 - accuracy: 0.9898 - auc: 0.9987 - val_loss: 0.3555 - val_accuracy: 0.9725 - val_auc: 0.9978 - lr: 1.8137e-04
Epoch 38/300
31/31 [==============================] - 2s 55ms/step - loss: 0.3457 - accuracy: 0.9827 - auc: 0.9969 - val_loss: 0.3565 - val_accuracy: 0.9725 - val_auc: 0.9965 - lr: 1.5781e-04
Epoch 39/300
31/31 [==============================] - 2s 55ms/step - loss: 0.3507 - accuracy: 0.9786 - auc: 0.9962 - val_loss: 0.3540 - val_accuracy: 0.9725 - val_auc: 0.9959 - lr: 1.3560e-04
Epoch 40/300
31/31 [==============================] - ETA: 0s - loss: 0.3312 - accuracy: 0.9908 - auc: 0.9979
Epoch 40: AUC improved from 0.9959 to 0.9959 at same accuracy 0.9817, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 67ms/step - loss: 0.3312 - accuracy: 0.9908 - auc: 0.9979 - val_loss: 0.3509 - val_accuracy: 0.9817 - val_auc: 0.9959 - lr: 1.1483e-04
Epoch 41/300
31/31 [==============================] - 2s 62ms/step - loss: 0.3466 - accuracy: 0.9858 - auc: 0.9960 - val_loss: 0.3499 - val_accuracy: 0.9817 - val_auc: 0.9956 - lr: 9.5582e-05
Epoch 42/300
31/31 [==============================] - 2s 64ms/step - loss: 0.3377 - accuracy: 0.9898 - auc: 0.9978 - val_loss: 0.3498 - val_accuracy: 0.9817 - val_auc: 0.9956 - lr: 7.7928e-05
Epoch 43/300
31/31 [==============================] - 2s 56ms/step - loss: 0.3576 - accuracy: 0.9776 - auc: 0.9944 - val_loss: 0.3489 - val_accuracy: 0.9817 - val_auc: 0.9958 - lr: 6.1940e-05
Epoch 44/300
31/31 [==============================] - ETA: 0s - loss: 0.3293 - accuracy: 0.9888 - auc: 0.9993
Epoch 44: AUC improved from 0.9959 to 0.9963 at same accuracy 0.9817, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 66ms/step - loss: 0.3293 - accuracy: 0.9888 - auc: 0.9993 - val_loss: 0.3471 - val_accuracy: 0.9817 - val_auc: 0.9963 - lr: 4.7682e-05
Epoch 45/300
31/31 [==============================] - ETA: 0s - loss: 0.3284 - accuracy: 0.9868 - auc: 0.9993
Epoch 45: AUC improved from 0.9963 to 0.9965 at same accuracy 0.9817, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 64ms/step - loss: 0.3284 - accuracy: 0.9868 - auc: 0.9993 - val_loss: 0.3457 - val_accuracy: 0.9817 - val_auc: 0.9965 - lr: 3.5208e-05
Epoch 46/300
30/31 [============================>.] - ETA: 0s - loss: 0.3238 - accuracy: 0.9927 - auc: 0.9995
Epoch 46: AUC improved from 0.9965 to 0.9970 at same accuracy 0.9817, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 65ms/step - loss: 0.3234 - accuracy: 0.9929 - auc: 0.9995 - val_loss: 0.3453 - val_accuracy: 0.9817 - val_auc: 0.9970 - lr: 2.4569e-05
Epoch 47/300
31/31 [==============================] - 2s 61ms/step - loss: 0.3367 - accuracy: 0.9878 - auc: 0.9986 - val_loss: 0.3458 - val_accuracy: 0.9817 - val_auc: 0.9968 - lr: 1.5807e-05
Epoch 48/300
31/31 [==============================] - 2s 62ms/step - loss: 0.3598 - accuracy: 0.9746 - auc: 0.9950 - val_loss: 0.3452 - val_accuracy: 0.9817 - val_auc: 0.9965 - lr: 8.9555e-06
Epoch 49/300
31/31 [==============================] - 2s 63ms/step - loss: 0.3339 - accuracy: 0.9878 - auc: 0.9977 - val_loss: 0.3451 - val_accuracy: 0.9817 - val_auc: 0.9965 - lr: 4.0423e-06
Epoch 50/300
31/31 [==============================] - 3s 94ms/step - loss: 0.3285 - accuracy: 0.9878 - auc: 0.9993 - val_loss: 0.3453 - val_accuracy: 0.9817 - val_auc: 0.9966 - lr: 1.0865e-06
Epoch 51/300
31/31 [==============================] - 2s 64ms/step - loss: 0.3445 - accuracy: 0.9827 - auc: 0.9971 - val_loss: 0.3892 - val_accuracy: 0.9541 - val_auc: 0.9943 - lr: 0.0010
Epoch 52/300
31/31 [==============================] - 2s 64ms/step - loss: 0.3836 - accuracy: 0.9654 - auc: 0.9883 - val_loss: 0.3896 - val_accuracy: 0.9633 - val_auc: 0.9943 - lr: 9.9901e-04
Epoch 53/300
31/31 [==============================] - ETA: 0s - loss: 0.3735 - accuracy: 0.9725 - auc: 0.9915
Epoch 53: AUC improved from 0.9970 to 0.9983 at same accuracy 0.9817, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 69ms/step - loss: 0.3735 - accuracy: 0.9725 - auc: 0.9915 - val_loss: 0.3373 - val_accuracy: 0.9817 - val_auc: 0.9983 - lr: 9.9606e-04
Epoch 54/300
31/31 [==============================] - 2s 74ms/step - loss: 0.3531 - accuracy: 0.9766 - auc: 0.9954 - val_loss: 0.3554 - val_accuracy: 0.9725 - val_auc: 0.9970 - lr: 9.9114e-04
Epoch 55/300
31/31 [==============================] - 3s 87ms/step - loss: 0.3411 - accuracy: 0.9858 - auc: 0.9973 - val_loss: 0.3979 - val_accuracy: 0.9450 - val_auc: 0.9953 - lr: 9.8429e-04
Epoch 56/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3474 - accuracy: 0.9786 - auc: 0.9954 - val_loss: 0.4318 - val_accuracy: 0.9450 - val_auc: 0.9926 - lr: 9.7553e-04
Epoch 57/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3467 - accuracy: 0.9807 - auc: 0.9952 - val_loss: 0.3775 - val_accuracy: 0.9633 - val_auc: 0.9941 - lr: 9.6489e-04
Epoch 58/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3460 - accuracy: 0.9776 - auc: 0.9963 - val_loss: 0.3666 - val_accuracy: 0.9633 - val_auc: 0.9970 - lr: 9.5242e-04
Epoch 59/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3327 - accuracy: 0.9797 - auc: 0.9987 - val_loss: 0.3434 - val_accuracy: 0.9817 - val_auc: 0.9980 - lr: 9.3816e-04
Epoch 60/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3319 - accuracy: 0.9837 - auc: 0.9973 - val_loss: 0.3329 - val_accuracy: 0.9725 - val_auc: 0.9986 - lr: 9.2217e-04
Epoch 61/300
31/31 [==============================] - 2s 52ms/step - loss: 0.3210 - accuracy: 0.9898 - auc: 0.9984 - val_loss: 0.3454 - val_accuracy: 0.9633 - val_auc: 0.9980 - lr: 9.0452e-04
Epoch 62/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3143 - accuracy: 0.9919 - auc: 0.9992 - val_loss: 0.3702 - val_accuracy: 0.9633 - val_auc: 0.9966 - lr: 8.8527e-04
Epoch 63/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3319 - accuracy: 0.9807 - auc: 0.9967 - val_loss: 0.3547 - val_accuracy: 0.9633 - val_auc: 0.9959 - lr: 8.6450e-04
Epoch 64/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3294 - accuracy: 0.9878 - auc: 0.9954 - val_loss: 0.3613 - val_accuracy: 0.9633 - val_auc: 0.9951 - lr: 8.4229e-04
Epoch 65/300
31/31 [==============================] - 2s 53ms/step - loss: 0.3223 - accuracy: 0.9878 - auc: 0.9977 - val_loss: 0.3411 - val_accuracy: 0.9725 - val_auc: 0.9956 - lr: 8.1873e-04
Epoch 66/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3105 - accuracy: 0.9908 - auc: 0.9984 - val_loss: 0.3642 - val_accuracy: 0.9633 - val_auc: 0.9934 - lr: 7.9391e-04
Epoch 67/300
31/31 [==============================] - ETA: 0s - loss: 0.3125 - accuracy: 0.9898 - auc: 0.9990
Epoch 67: AUC improved from 0.9983 to 1.0000 at same accuracy 0.9817, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 65ms/step - loss: 0.3125 - accuracy: 0.9898 - auc: 0.9990 - val_loss: 0.3177 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 7.6794e-04
Epoch 68/300
31/31 [==============================] - 2s 62ms/step - loss: 0.3313 - accuracy: 0.9797 - auc: 0.9952 - val_loss: 0.3732 - val_accuracy: 0.9633 - val_auc: 0.9926 - lr: 7.4090e-04
Epoch 69/300
31/31 [==============================] - ETA: 0s - loss: 0.3231 - accuracy: 0.9858 - auc: 0.9961
Epoch 69: accuracy improved from 0.9817 to 0.9908, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 64ms/step - loss: 0.3231 - accuracy: 0.9858 - auc: 0.9961 - val_loss: 0.3027 - val_accuracy: 0.9908 - val_auc: 0.9992 - lr: 7.1292e-04
Epoch 70/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3148 - accuracy: 0.9898 - auc: 0.9975 - val_loss: 0.3573 - val_accuracy: 0.9633 - val_auc: 0.9975 - lr: 6.8409e-04
Epoch 71/300
31/31 [==============================] - 2s 68ms/step - loss: 0.3009 - accuracy: 0.9949 - auc: 0.9995 - val_loss: 0.3179 - val_accuracy: 0.9817 - val_auc: 0.9986 - lr: 6.5454e-04
Epoch 72/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3161 - accuracy: 0.9868 - auc: 0.9977 - val_loss: 0.3087 - val_accuracy: 0.9817 - val_auc: 0.9971 - lr: 6.2438e-04
Epoch 73/300
31/31 [==============================] - 2s 56ms/step - loss: 0.3046 - accuracy: 0.9929 - auc: 0.9990 - val_loss: 0.3199 - val_accuracy: 0.9817 - val_auc: 0.9985 - lr: 5.9373e-04
Epoch 74/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3084 - accuracy: 0.9898 - auc: 0.9979 - val_loss: 0.3219 - val_accuracy: 0.9725 - val_auc: 0.9990 - lr: 5.6271e-04
Epoch 75/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3023 - accuracy: 0.9898 - auc: 0.9985 - val_loss: 0.3153 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 5.3144e-04
Epoch 76/300
31/31 [==============================] - 2s 62ms/step - loss: 0.3024 - accuracy: 0.9919 - auc: 0.9993 - val_loss: 0.3251 - val_accuracy: 0.9725 - val_auc: 0.9983 - lr: 5.0005e-04
Epoch 77/300
31/31 [==============================] - 2s 63ms/step - loss: 0.3003 - accuracy: 0.9898 - auc: 0.9990 - val_loss: 0.3306 - val_accuracy: 0.9725 - val_auc: 0.9973 - lr: 4.6866e-04
Epoch 78/300
31/31 [==============================] - 2s 64ms/step - loss: 0.2925 - accuracy: 0.9929 - auc: 0.9999 - val_loss: 0.3064 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 4.3739e-04
Epoch 79/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3096 - accuracy: 0.9858 - auc: 0.9979 - val_loss: 0.3226 - val_accuracy: 0.9725 - val_auc: 0.9981 - lr: 4.0637e-04
Epoch 80/300
31/31 [==============================] - 3s 92ms/step - loss: 0.2956 - accuracy: 0.9949 - auc: 0.9990 - val_loss: 0.3102 - val_accuracy: 0.9725 - val_auc: 0.9990 - lr: 3.7572e-04
Epoch 81/300
31/31 [==============================] - 2s 61ms/step - loss: 0.2891 - accuracy: 0.9969 - auc: 0.9998 - val_loss: 0.2957 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 3.4556e-04
Epoch 82/300
31/31 [==============================] - 2s 61ms/step - loss: 0.2920 - accuracy: 0.9939 - auc: 0.9998 - val_loss: 0.3303 - val_accuracy: 0.9725 - val_auc: 0.9988 - lr: 3.1601e-04
Epoch 83/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2928 - accuracy: 0.9929 - auc: 0.9993 - val_loss: 0.3361 - val_accuracy: 0.9725 - val_auc: 0.9981 - lr: 2.8718e-04
Epoch 84/300
31/31 [==============================] - 2s 57ms/step - loss: 0.2857 - accuracy: 0.9980 - auc: 0.9991 - val_loss: 0.3363 - val_accuracy: 0.9725 - val_auc: 0.9983 - lr: 2.5920e-04
Epoch 85/300
31/31 [==============================] - 2s 54ms/step - loss: 0.2957 - accuracy: 0.9929 - auc: 0.9980 - val_loss: 0.3324 - val_accuracy: 0.9725 - val_auc: 0.9983 - lr: 2.3216e-04
Epoch 86/300
31/31 [==============================] - 2s 57ms/step - loss: 0.2957 - accuracy: 0.9908 - auc: 0.9979 - val_loss: 0.3287 - val_accuracy: 0.9725 - val_auc: 0.9981 - lr: 2.0619e-04
Epoch 87/300
31/31 [==============================] - 2s 63ms/step - loss: 0.2903 - accuracy: 0.9929 - auc: 0.9998 - val_loss: 0.3263 - val_accuracy: 0.9725 - val_auc: 0.9985 - lr: 1.8137e-04
Epoch 88/300
31/31 [==============================] - 2s 63ms/step - loss: 0.2916 - accuracy: 0.9959 - auc: 0.9997 - val_loss: 0.3177 - val_accuracy: 0.9817 - val_auc: 0.9988 - lr: 1.5781e-04
Epoch 89/300
31/31 [==============================] - 2s 62ms/step - loss: 0.2851 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.3176 - val_accuracy: 0.9817 - val_auc: 0.9988 - lr: 1.3560e-04
Epoch 90/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2933 - accuracy: 0.9939 - auc: 0.9991 - val_loss: 0.3180 - val_accuracy: 0.9817 - val_auc: 0.9988 - lr: 1.1483e-04
Epoch 91/300
31/31 [==============================] - 2s 59ms/step - loss: 0.2805 - accuracy: 1.0000 - auc: 1.0000 - val_loss: 0.3189 - val_accuracy: 0.9817 - val_auc: 0.9983 - lr: 9.5582e-05
Epoch 92/300
31/31 [==============================] - 2s 64ms/step - loss: 0.2881 - accuracy: 0.9939 - auc: 0.9996 - val_loss: 0.3164 - val_accuracy: 0.9817 - val_auc: 0.9992 - lr: 7.7928e-05
Epoch 93/300
31/31 [==============================] - 2s 62ms/step - loss: 0.2804 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.3157 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 6.1940e-05
Epoch 94/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2895 - accuracy: 0.9969 - auc: 0.9991 - val_loss: 0.3152 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 4.7682e-05
Epoch 95/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2909 - accuracy: 0.9939 - auc: 0.9991 - val_loss: 0.3153 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 3.5208e-05
Epoch 96/300
31/31 [==============================] - 2s 57ms/step - loss: 0.2941 - accuracy: 0.9929 - auc: 0.9977 - val_loss: 0.3151 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 2.4569e-05
Epoch 97/300
31/31 [==============================] - 2s 60ms/step - loss: 0.2872 - accuracy: 0.9939 - auc: 0.9998 - val_loss: 0.3158 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 1.5807e-05
Epoch 98/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2966 - accuracy: 0.9919 - auc: 0.9987 - val_loss: 0.3159 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 8.9555e-06
Epoch 99/300
31/31 [==============================] - 2s 56ms/step - loss: 0.2885 - accuracy: 0.9959 - auc: 0.9993 - val_loss: 0.3158 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 4.0423e-06
Epoch 100/300
31/31 [==============================] - 2s 57ms/step - loss: 0.2820 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.3155 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 1.0865e-06
Epoch 101/300
31/31 [==============================] - ETA: 0s - loss: 0.3023 - accuracy: 0.9888 - auc: 0.9973
Epoch 101: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
31/31 [==============================] - 2s 57ms/step - loss: 0.3023 - accuracy: 0.9888 - auc: 0.9973 - val_loss: 0.3501 - val_accuracy: 0.9633 - val_auc: 0.9953 - lr: 0.0010
Epoch 102/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3083 - accuracy: 0.9847 - auc: 0.9966 - val_loss: 0.3103 - val_accuracy: 0.9817 - val_auc: 0.9973 - lr: 9.9901e-04
Epoch 103/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3150 - accuracy: 0.9827 - auc: 0.9958 - val_loss: 0.3796 - val_accuracy: 0.9541 - val_auc: 0.9887 - lr: 9.9606e-04
Epoch 104/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3188 - accuracy: 0.9766 - auc: 0.9950 - val_loss: 0.3752 - val_accuracy: 0.9541 - val_auc: 0.9888 - lr: 9.9114e-04
Epoch 105/300
31/31 [==============================] - 2s 66ms/step - loss: 0.3007 - accuracy: 0.9858 - auc: 0.9980 - val_loss: 0.3134 - val_accuracy: 0.9725 - val_auc: 0.9988 - lr: 9.8429e-04
Epoch 106/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2816 - accuracy: 0.9959 - auc: 0.9997 - val_loss: 0.3160 - val_accuracy: 0.9817 - val_auc: 0.9954 - lr: 9.7553e-04
Epoch 107/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2942 - accuracy: 0.9878 - auc: 0.9984 - val_loss: 0.3070 - val_accuracy: 0.9725 - val_auc: 0.9985 - lr: 9.6489e-04
Epoch 108/300
31/31 [==============================] - 2s 57ms/step - loss: 0.2879 - accuracy: 0.9888 - auc: 0.9980 - val_loss: 0.3176 - val_accuracy: 0.9725 - val_auc: 0.9965 - lr: 9.5242e-04
Epoch 109/300
31/31 [==============================] - 2s 57ms/step - loss: 0.2786 - accuracy: 0.9949 - auc: 0.9990 - val_loss: 0.3093 - val_accuracy: 0.9633 - val_auc: 0.9976 - lr: 9.3816e-04
Epoch 110/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3079 - accuracy: 0.9756 - auc: 0.9952 - val_loss: 0.3028 - val_accuracy: 0.9817 - val_auc: 0.9961 - lr: 9.2217e-04
Epoch 111/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3017 - accuracy: 0.9797 - auc: 0.9972 - val_loss: 0.3167 - val_accuracy: 0.9725 - val_auc: 0.9986 - lr: 9.0452e-04
Epoch 112/300
31/31 [==============================] - 2s 60ms/step - loss: 0.2979 - accuracy: 0.9807 - auc: 0.9970 - val_loss: 0.3817 - val_accuracy: 0.9450 - val_auc: 0.9897 - lr: 8.8527e-04
Epoch 113/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2785 - accuracy: 0.9919 - auc: 0.9993 - val_loss: 0.3300 - val_accuracy: 0.9725 - val_auc: 0.9929 - lr: 8.6450e-04
Epoch 114/300
31/31 [==============================] - 2s 56ms/step - loss: 0.2786 - accuracy: 0.9949 - auc: 0.9967 - val_loss: 0.3198 - val_accuracy: 0.9725 - val_auc: 0.9983 - lr: 8.4229e-04
Epoch 115/300
31/31 [==============================] - 2s 59ms/step - loss: 0.2823 - accuracy: 0.9908 - auc: 0.9978 - val_loss: 0.3067 - val_accuracy: 0.9725 - val_auc: 0.9976 - lr: 8.1873e-04
Epoch 116/300
31/31 [==============================] - 2s 57ms/step - loss: 0.2725 - accuracy: 0.9929 - auc: 0.9988 - val_loss: 0.3022 - val_accuracy: 0.9725 - val_auc: 0.9978 - lr: 7.9391e-04
Epoch 117/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2873 - accuracy: 0.9878 - auc: 0.9963 - val_loss: 0.2820 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 7.6794e-04
Epoch 118/300
31/31 [==============================] - ETA: 0s - loss: 0.2762 - accuracy: 0.9908 - auc: 0.9983
Epoch 118: AUC improved from 0.9992 to 1.0000 at same accuracy 0.9908, saving model to models/ALL_fold3_best.h5
31/31 [==============================] - 2s 66ms/step - loss: 0.2762 - accuracy: 0.9908 - auc: 0.9983 - val_loss: 0.2565 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 7.4090e-04
Epoch 119/300
31/31 [==============================] - 2s 59ms/step - loss: 0.2703 - accuracy: 0.9939 - auc: 0.9991 - val_loss: 0.2708 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 7.1292e-04
Epoch 120/300
31/31 [==============================] - 2s 59ms/step - loss: 0.2752 - accuracy: 0.9908 - auc: 0.9985 - val_loss: 0.2580 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 6.8409e-04
Epoch 121/300
31/31 [==============================] - 2s 59ms/step - loss: 0.2623 - accuracy: 0.9959 - auc: 0.9999 - val_loss: 0.2819 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 6.5454e-04
Epoch 122/300
31/31 [==============================] - 2s 54ms/step - loss: 0.2575 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2774 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 6.2438e-04
Epoch 123/300
31/31 [==============================] - 2s 53ms/step - loss: 0.2521 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2612 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 5.9373e-04
Epoch 124/300
31/31 [==============================] - 2s 65ms/step - loss: 0.2672 - accuracy: 0.9908 - auc: 0.9991 - val_loss: 0.2987 - val_accuracy: 0.9725 - val_auc: 0.9975 - lr: 5.6271e-04
Epoch 125/300
31/31 [==============================] - 2s 48ms/step - loss: 0.2662 - accuracy: 0.9898 - auc: 0.9993 - val_loss: 0.3029 - val_accuracy: 0.9725 - val_auc: 0.9986 - lr: 5.3144e-04
Epoch 126/300
31/31 [==============================] - 1s 47ms/step - loss: 0.2727 - accuracy: 0.9919 - auc: 0.9952 - val_loss: 0.2978 - val_accuracy: 0.9725 - val_auc: 0.9976 - lr: 5.0005e-04
Epoch 127/300
31/31 [==============================] - 2s 53ms/step - loss: 0.2576 - accuracy: 0.9959 - auc: 0.9997 - val_loss: 0.2999 - val_accuracy: 0.9633 - val_auc: 0.9978 - lr: 4.6866e-04
Epoch 128/300
31/31 [==============================] - 2s 49ms/step - loss: 0.2590 - accuracy: 0.9980 - auc: 0.9989 - val_loss: 0.2812 - val_accuracy: 0.9817 - val_auc: 0.9988 - lr: 4.3739e-04
Epoch 129/300
31/31 [==============================] - 2s 53ms/step - loss: 0.2529 - accuracy: 0.9959 - auc: 0.9998 - val_loss: 0.2885 - val_accuracy: 0.9817 - val_auc: 0.9968 - lr: 4.0637e-04
Epoch 129: early stopping

Restoring best model from epoch 118 with accuracy 0.9908 and AUC 1.0000

--- Fold 3 Results (threshold=0.5) ---
**ACCURACY: 0.9908**
AUC: 1.0000
Sensitivity (Recall): 0.9828
Precision: 1.0000
F1-Score: 0.9913
Specificity: 1.0000

============================================================
FOLD 4/10
============================================================

Training fold 4 (selecting best model by accuracy, then AUC)...
Epoch 1/300
31/31 [==============================] - ETA: 0s - loss: 0.8946 - accuracy: 0.5483 - auc: 0.5814
Epoch 1: accuracy improved from -inf to 0.6606, saving model to models/ALL_fold4_best.h5
31/31 [==============================] - 11s 91ms/step - loss: 0.8946 - accuracy: 0.5483 - auc: 0.5814 - val_loss: 0.8553 - val_accuracy: 0.6606 - val_auc: 0.8137 - lr: 0.0010
Epoch 2/300
31/31 [==============================] - ETA: 0s - loss: 0.8262 - accuracy: 0.6175 - auc: 0.6829
Epoch 2: accuracy improved from 0.6606 to 0.7615, saving model to models/ALL_fold4_best.h5
31/31 [==============================] - 2s 63ms/step - loss: 0.8262 - accuracy: 0.6175 - auc: 0.6829 - val_loss: 0.8022 - val_accuracy: 0.7615 - val_auc: 0.8580 - lr: 9.9901e-04
Epoch 3/300
31/31 [==============================] - 2s 55ms/step - loss: 0.7903 - accuracy: 0.6836 - auc: 0.7503 - val_loss: 0.7321 - val_accuracy: 0.7339 - val_auc: 0.8812 - lr: 9.9606e-04
Epoch 4/300
31/31 [==============================] - ETA: 0s - loss: 0.7229 - accuracy: 0.7548 - auc: 0.8447
Epoch 4: accuracy improved from 0.7615 to 0.7798, saving model to models/ALL_fold4_best.h5
31/31 [==============================] - 2s 63ms/step - loss: 0.7229 - accuracy: 0.7548 - auc: 0.8447 - val_loss: 0.6911 - val_accuracy: 0.7798 - val_auc: 0.9074 - lr: 9.9114e-04
Epoch 5/300
30/31 [============================>.] - ETA: 0s - loss: 0.6782 - accuracy: 0.8052 - auc: 0.8870
Epoch 5: accuracy improved from 0.7798 to 0.8532, saving model to models/ALL_fold4_best.h5
31/31 [==============================] - 2s 63ms/step - loss: 0.6771 - accuracy: 0.8067 - auc: 0.8880 - val_loss: 0.6354 - val_accuracy: 0.8532 - val_auc: 0.9317 - lr: 9.8429e-04
Epoch 6/300
31/31 [==============================] - ETA: 0s - loss: 0.6031 - accuracy: 0.8759 - auc: 0.9375
Epoch 6: accuracy improved from 0.8532 to 0.8716, saving model to models/ALL_fold4_best.h5
31/31 [==============================] - 2s 61ms/step - loss: 0.6031 - accuracy: 0.8759 - auc: 0.9375 - val_loss: 0.5840 - val_accuracy: 0.8716 - val_auc: 0.9518 - lr: 9.7553e-04
Epoch 7/300
31/31 [==============================] - ETA: 0s - loss: 0.5694 - accuracy: 0.8749 - auc: 0.9474
Epoch 7: accuracy improved from 0.8716 to 0.9174, saving model to models/ALL_fold4_best.h5
31/31 [==============================] - 2s 63ms/step - loss: 0.5694 - accuracy: 0.8749 - auc: 0.9474 - val_loss: 0.5218 - val_accuracy: 0.9174 - val_auc: 0.9777 - lr: 9.6489e-04
Epoch 8/300
31/31 [==============================] - ETA: 0s - loss: 0.5301 - accuracy: 0.9044 - auc: 0.9626
Epoch 8: accuracy improved from 0.9174 to 0.9266, saving model to models/ALL_fold4_best.h5
31/31 [==============================] - 2s 62ms/step - loss: 0.5301 - accuracy: 0.9044 - auc: 0.9626 - val_loss: 0.4636 - val_accuracy: 0.9266 - val_auc: 0.9858 - lr: 9.5242e-04
Epoch 9/300
31/31 [==============================] - ETA: 0s - loss: 0.4864 - accuracy: 0.9207 - auc: 0.9747
Epoch 9: accuracy improved from 0.9266 to 0.9725, saving model to models/ALL_fold4_best.h5
31/31 [==============================] - 2s 61ms/step - loss: 0.4864 - accuracy: 0.9207 - auc: 0.9747 - val_loss: 0.4220 - val_accuracy: 0.9725 - val_auc: 0.9932 - lr: 9.3816e-04
Epoch 10/300
30/31 [============================>.] - ETA: 0s - loss: 0.4545 - accuracy: 0.9469 - auc: 0.9846
Epoch 10: accuracy improved from 0.9725 to 0.9817, saving model to models/ALL_fold4_best.h5
31/31 [==============================] - 2s 63ms/step - loss: 0.4529 - accuracy: 0.9481 - auc: 0.9851 - val_loss: 0.3821 - val_accuracy: 0.9817 - val_auc: 0.9946 - lr: 9.2217e-04
Epoch 11/300
31/31 [==============================] - 2s 58ms/step - loss: 0.4311 - accuracy: 0.9481 - auc: 0.9879 - val_loss: 0.3776 - val_accuracy: 0.9541 - val_auc: 0.9959 - lr: 9.0452e-04
Epoch 12/300
31/31 [==============================] - 2s 58ms/step - loss: 0.4207 - accuracy: 0.9502 - auc: 0.9877 - val_loss: 0.4089 - val_accuracy: 0.9266 - val_auc: 0.9888 - lr: 8.8527e-04
Epoch 13/300
31/31 [==============================] - ETA: 0s - loss: 0.4159 - accuracy: 0.9532 - auc: 0.9876
Epoch 13: AUC improved from 0.9946 to 0.9953 at same accuracy 0.9817, saving model to models/ALL_fold4_best.h5
31/31 [==============================] - 2s 64ms/step - loss: 0.4159 - accuracy: 0.9532 - auc: 0.9876 - val_loss: 0.3578 - val_accuracy: 0.9817 - val_auc: 0.9953 - lr: 8.6450e-04
Epoch 14/300
31/31 [==============================] - ETA: 0s - loss: 0.4003 - accuracy: 0.9644 - auc: 0.9890
Epoch 14: accuracy improved from 0.9817 to 1.0000, saving model to models/ALL_fold4_best.h5

*** ACHIEVED 100% VALIDATION ACCURACY AT EPOCH 14 WITH AUC 1.0000! ***

31/31 [==============================] - 2s 63ms/step - loss: 0.4003 - accuracy: 0.9644 - auc: 0.9890 - val_loss: 0.3192 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 8.4229e-04
Epoch 15/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3830 - accuracy: 0.9674 - auc: 0.9945 - val_loss: 0.3856 - val_accuracy: 0.9541 - val_auc: 0.9956 - lr: 8.1873e-04
Epoch 16/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3933 - accuracy: 0.9685 - auc: 0.9878 - val_loss: 0.3904 - val_accuracy: 0.9541 - val_auc: 0.9963 - lr: 7.9391e-04
Epoch 17/300
31/31 [==============================] - 2s 63ms/step - loss: 0.3891 - accuracy: 0.9674 - auc: 0.9907 - val_loss: 0.3306 - val_accuracy: 0.9908 - val_auc: 0.9981 - lr: 7.6794e-04
Epoch 18/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3673 - accuracy: 0.9705 - auc: 0.9960 - val_loss: 0.3254 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 7.4090e-04
Epoch 19/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3758 - accuracy: 0.9634 - auc: 0.9947 - val_loss: 0.3080 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 7.1292e-04
Epoch 20/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3788 - accuracy: 0.9654 - auc: 0.9926 - val_loss: 0.3108 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 6.8409e-04
Epoch 21/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3562 - accuracy: 0.9817 - auc: 0.9964 - val_loss: 0.3182 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 6.5454e-04
Epoch 22/300
31/31 [==============================] - 1s 47ms/step - loss: 0.3525 - accuracy: 0.9807 - auc: 0.9969 - val_loss: 0.3451 - val_accuracy: 0.9633 - val_auc: 0.9993 - lr: 6.2438e-04
Epoch 23/300
31/31 [==============================] - 1s 47ms/step - loss: 0.3591 - accuracy: 0.9736 - auc: 0.9953 - val_loss: 0.3612 - val_accuracy: 0.9633 - val_auc: 0.9968 - lr: 5.9373e-04
Epoch 24/300
31/31 [==============================] - 1s 47ms/step - loss: 0.3616 - accuracy: 0.9766 - auc: 0.9948 - val_loss: 0.3698 - val_accuracy: 0.9633 - val_auc: 0.9976 - lr: 5.6271e-04
Epoch 25/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3526 - accuracy: 0.9786 - auc: 0.9971 - val_loss: 0.3474 - val_accuracy: 0.9725 - val_auc: 0.9978 - lr: 5.3144e-04
Epoch 26/300
31/31 [==============================] - 2s 53ms/step - loss: 0.3728 - accuracy: 0.9746 - auc: 0.9901 - val_loss: 0.3305 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 5.0005e-04
Epoch 27/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3353 - accuracy: 0.9898 - auc: 0.9990 - val_loss: 0.3316 - val_accuracy: 0.9817 - val_auc: 0.9986 - lr: 4.6866e-04
Epoch 28/300
31/31 [==============================] - 2s 55ms/step - loss: 0.3486 - accuracy: 0.9797 - auc: 0.9966 - val_loss: 0.3279 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 4.3739e-04
Epoch 29/300
31/31 [==============================] - 2s 55ms/step - loss: 0.3607 - accuracy: 0.9736 - auc: 0.9951 - val_loss: 0.3390 - val_accuracy: 0.9817 - val_auc: 0.9992 - lr: 4.0637e-04
Epoch 30/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3518 - accuracy: 0.9817 - auc: 0.9944 - val_loss: 0.3395 - val_accuracy: 0.9817 - val_auc: 0.9983 - lr: 3.7572e-04
Epoch 31/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3251 - accuracy: 0.9959 - auc: 0.9995 - val_loss: 0.3301 - val_accuracy: 0.9817 - val_auc: 0.9978 - lr: 3.4556e-04
Epoch 32/300
31/31 [==============================] - 2s 55ms/step - loss: 0.3291 - accuracy: 0.9898 - auc: 0.9994 - val_loss: 0.3300 - val_accuracy: 0.9817 - val_auc: 0.9986 - lr: 3.1601e-04
Epoch 33/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3301 - accuracy: 0.9878 - auc: 0.9987 - val_loss: 0.3200 - val_accuracy: 0.9908 - val_auc: 0.9986 - lr: 2.8718e-04
Epoch 34/300
31/31 [==============================] - 2s 56ms/step - loss: 0.3209 - accuracy: 0.9949 - auc: 0.9998 - val_loss: 0.3240 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 2.5920e-04
Epoch 35/300
31/31 [==============================] - 2s 61ms/step - loss: 0.3402 - accuracy: 0.9837 - auc: 0.9969 - val_loss: 0.3340 - val_accuracy: 0.9725 - val_auc: 0.9990 - lr: 2.3216e-04
Epoch 36/300
31/31 [==============================] - 2s 61ms/step - loss: 0.3308 - accuracy: 0.9868 - auc: 0.9985 - val_loss: 0.3195 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 2.0619e-04
Epoch 37/300
31/31 [==============================] - 2s 63ms/step - loss: 0.3258 - accuracy: 0.9898 - auc: 0.9993 - val_loss: 0.3203 - val_accuracy: 0.9908 - val_auc: 0.9990 - lr: 1.8137e-04
Epoch 38/300
31/31 [==============================] - 2s 54ms/step - loss: 0.3243 - accuracy: 0.9898 - auc: 0.9989 - val_loss: 0.3220 - val_accuracy: 0.9908 - val_auc: 0.9983 - lr: 1.5781e-04
Epoch 39/300
30/31 [============================>.] - ETA: 0s - loss: 0.3194 - accuracy: 0.9937 - auc: 0.9998
Epoch 39: ReduceLROnPlateau reducing learning rate to 6.780106923542917e-05.
31/31 [==============================] - 2s 58ms/step - loss: 0.3215 - accuracy: 0.9929 - auc: 0.9997 - val_loss: 0.3159 - val_accuracy: 0.9908 - val_auc: 0.9985 - lr: 1.3560e-04
Epoch 40/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3293 - accuracy: 0.9898 - auc: 0.9971 - val_loss: 0.3145 - val_accuracy: 0.9908 - val_auc: 0.9990 - lr: 1.1483e-04
Epoch 41/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3245 - accuracy: 0.9878 - auc: 0.9993 - val_loss: 0.3171 - val_accuracy: 0.9908 - val_auc: 0.9992 - lr: 9.5582e-05
Epoch 42/300
31/31 [==============================] - 2s 62ms/step - loss: 0.3095 - accuracy: 1.0000 - auc: 1.0000 - val_loss: 0.3130 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 7.7928e-05
Epoch 43/300
31/31 [==============================] - 2s 62ms/step - loss: 0.3332 - accuracy: 0.9888 - auc: 0.9965 - val_loss: 0.3091 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 6.1940e-05
Epoch 44/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3218 - accuracy: 0.9908 - auc: 0.9994 - val_loss: 0.3032 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 4.7682e-05
Epoch 45/300
31/31 [==============================] - 2s 56ms/step - loss: 0.3300 - accuracy: 0.9868 - auc: 0.9989 - val_loss: 0.3066 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 3.5208e-05
Epoch 46/300
31/31 [==============================] - 2s 61ms/step - loss: 0.3149 - accuracy: 0.9949 - auc: 0.9996 - val_loss: 0.3051 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 2.4569e-05
Epoch 47/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3210 - accuracy: 0.9908 - auc: 0.9994 - val_loss: 0.3057 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 1.5807e-05
Epoch 48/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3193 - accuracy: 0.9919 - auc: 0.9997 - val_loss: 0.3068 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 8.9555e-06
Epoch 49/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3155 - accuracy: 0.9949 - auc: 0.9997 - val_loss: 0.3069 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 4.0423e-06
Epoch 50/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3209 - accuracy: 0.9919 - auc: 0.9988 - val_loss: 0.3078 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 1.0865e-06
Epoch 51/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3375 - accuracy: 0.9807 - auc: 0.9977 - val_loss: 0.3337 - val_accuracy: 0.9633 - val_auc: 0.9990 - lr: 0.0010
Epoch 52/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3480 - accuracy: 0.9797 - auc: 0.9942 - val_loss: 0.3445 - val_accuracy: 0.9725 - val_auc: 0.9985 - lr: 9.9901e-04
Epoch 53/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3815 - accuracy: 0.9573 - auc: 0.9887 - val_loss: 0.3308 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 9.9606e-04
Epoch 54/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3373 - accuracy: 0.9817 - auc: 0.9974 - val_loss: 0.3380 - val_accuracy: 0.9817 - val_auc: 0.9975 - lr: 9.9114e-04
Epoch 55/300
31/31 [==============================] - 2s 64ms/step - loss: 0.3272 - accuracy: 0.9827 - auc: 0.9984 - val_loss: 0.3211 - val_accuracy: 0.9817 - val_auc: 0.9976 - lr: 9.8429e-04
Epoch 56/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3421 - accuracy: 0.9756 - auc: 0.9955 - val_loss: 0.3390 - val_accuracy: 0.9633 - val_auc: 0.9995 - lr: 9.7553e-04
Epoch 57/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3195 - accuracy: 0.9878 - auc: 0.9977 - val_loss: 0.3103 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 9.6489e-04
Epoch 58/300
31/31 [==============================] - 2s 61ms/step - loss: 0.3212 - accuracy: 0.9878 - auc: 0.9983 - val_loss: 0.3797 - val_accuracy: 0.9450 - val_auc: 0.9953 - lr: 9.5242e-04
Epoch 59/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3344 - accuracy: 0.9827 - auc: 0.9952 - val_loss: 0.3733 - val_accuracy: 0.9633 - val_auc: 0.9895 - lr: 9.3816e-04
Epoch 60/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3311 - accuracy: 0.9807 - auc: 0.9959 - val_loss: 0.3096 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 9.2217e-04
Epoch 61/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3218 - accuracy: 0.9817 - auc: 0.9974 - val_loss: 0.2915 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 9.0452e-04
Epoch 62/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3217 - accuracy: 0.9827 - auc: 0.9967 - val_loss: 0.3524 - val_accuracy: 0.9633 - val_auc: 0.9963 - lr: 8.8527e-04
Epoch 63/300
31/31 [==============================] - 2s 56ms/step - loss: 0.3319 - accuracy: 0.9786 - auc: 0.9948 - val_loss: 0.3875 - val_accuracy: 0.9541 - val_auc: 0.9929 - lr: 8.6450e-04
Epoch 64/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3324 - accuracy: 0.9797 - auc: 0.9945 - val_loss: 0.3212 - val_accuracy: 0.9725 - val_auc: 0.9986 - lr: 8.4229e-04
Epoch 65/300
31/31 [==============================] - 1s 47ms/step - loss: 0.3015 - accuracy: 0.9919 - auc: 0.9980 - val_loss: 0.3146 - val_accuracy: 0.9725 - val_auc: 0.9990 - lr: 8.1873e-04
Epoch 66/300
31/31 [==============================] - 1s 47ms/step - loss: 0.3183 - accuracy: 0.9827 - auc: 0.9963 - val_loss: 0.2834 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 7.9391e-04
Epoch 67/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3312 - accuracy: 0.9756 - auc: 0.9949 - val_loss: 0.3034 - val_accuracy: 0.9908 - val_auc: 0.9981 - lr: 7.6794e-04
Epoch 68/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3086 - accuracy: 0.9858 - auc: 0.9974 - val_loss: 0.2765 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 7.4090e-04
Epoch 69/300
31/31 [==============================] - 2s 51ms/step - loss: 0.2967 - accuracy: 0.9939 - auc: 0.9982 - val_loss: 0.2750 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 7.1292e-04
Epoch 70/300
31/31 [==============================] - 1s 48ms/step - loss: 0.2945 - accuracy: 0.9929 - auc: 0.9993 - val_loss: 0.2812 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 6.8409e-04
Epoch 71/300
31/31 [==============================] - 2s 51ms/step - loss: 0.2960 - accuracy: 0.9919 - auc: 0.9988 - val_loss: 0.2723 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 6.5454e-04
Epoch 72/300
31/31 [==============================] - 2s 54ms/step - loss: 0.3056 - accuracy: 0.9858 - auc: 0.9973 - val_loss: 0.2706 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 6.2438e-04
Epoch 73/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2920 - accuracy: 0.9929 - auc: 0.9983 - val_loss: 0.2732 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 5.9373e-04
Epoch 74/300
31/31 [==============================] - 2s 55ms/step - loss: 0.2866 - accuracy: 0.9939 - auc: 0.9986 - val_loss: 0.2801 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 5.6271e-04
Epoch 74: early stopping

Restoring best model from epoch 14 with accuracy 1.0000 and AUC 1.0000

--- Fold 4 Results (threshold=0.5) ---
**ACCURACY: 1.0000**
AUC: 1.0000
Sensitivity (Recall): 1.0000
Precision: 1.0000
F1-Score: 1.0000
Specificity: 1.0000

*** ACHIEVED 100% ACCURACY ON FOLD 4! ***

============================================================
FOLD 5/10
============================================================

Training fold 5 (selecting best model by accuracy, then AUC)...
Epoch 1/300
31/31 [==============================] - ETA: 0s - loss: 0.9369 - accuracy: 0.5341 - auc: 0.5574
Epoch 1: accuracy improved from -inf to 0.6697, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 11s 91ms/step - loss: 0.9369 - accuracy: 0.5341 - auc: 0.5574 - val_loss: 0.8242 - val_accuracy: 0.6697 - val_auc: 0.8364 - lr: 0.0010
Epoch 2/300
31/31 [==============================] - ETA: 0s - loss: 0.8556 - accuracy: 0.5921 - auc: 0.6591
Epoch 2: accuracy improved from 0.6697 to 0.8165, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 2s 60ms/step - loss: 0.8556 - accuracy: 0.5921 - auc: 0.6591 - val_loss: 0.7684 - val_accuracy: 0.8165 - val_auc: 0.8472 - lr: 9.9901e-04
Epoch 3/300
31/31 [==============================] - ETA: 0s - loss: 0.7654 - accuracy: 0.6704 - auc: 0.7659
Epoch 3: accuracy improved from 0.8165 to 0.8349, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 2s 62ms/step - loss: 0.7654 - accuracy: 0.6704 - auc: 0.7659 - val_loss: 0.7148 - val_accuracy: 0.8349 - val_auc: 0.8960 - lr: 9.9606e-04
Epoch 4/300
30/31 [============================>.] - ETA: 0s - loss: 0.7162 - accuracy: 0.7344 - auc: 0.8300
Epoch 4: accuracy improved from 0.8349 to 0.8440, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 2s 61ms/step - loss: 0.7148 - accuracy: 0.7375 - auc: 0.8322 - val_loss: 0.6680 - val_accuracy: 0.8440 - val_auc: 0.9212 - lr: 9.9114e-04
Epoch 5/300
30/31 [============================>.] - ETA: 0s - loss: 0.6594 - accuracy: 0.7906 - auc: 0.8839
Epoch 5: accuracy improved from 0.8440 to 0.8624, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 2s 61ms/step - loss: 0.6573 - accuracy: 0.7945 - auc: 0.8861 - val_loss: 0.6226 - val_accuracy: 0.8624 - val_auc: 0.9432 - lr: 9.8429e-04
Epoch 6/300
31/31 [==============================] - ETA: 0s - loss: 0.6484 - accuracy: 0.8098 - auc: 0.8894
Epoch 6: accuracy improved from 0.8624 to 0.8716, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 2s 63ms/step - loss: 0.6484 - accuracy: 0.8098 - auc: 0.8894 - val_loss: 0.5701 - val_accuracy: 0.8716 - val_auc: 0.9621 - lr: 9.7553e-04
Epoch 7/300
31/31 [==============================] - ETA: 0s - loss: 0.6029 - accuracy: 0.8586 - auc: 0.9285
Epoch 7: accuracy improved from 0.8716 to 0.8899, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 2s 62ms/step - loss: 0.6029 - accuracy: 0.8586 - auc: 0.9285 - val_loss: 0.5356 - val_accuracy: 0.8899 - val_auc: 0.9706 - lr: 9.6489e-04
Epoch 8/300
31/31 [==============================] - ETA: 0s - loss: 0.5472 - accuracy: 0.8932 - auc: 0.9533
Epoch 8: accuracy improved from 0.8899 to 0.9174, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 2s 63ms/step - loss: 0.5472 - accuracy: 0.8932 - auc: 0.9533 - val_loss: 0.4964 - val_accuracy: 0.9174 - val_auc: 0.9806 - lr: 9.5242e-04
Epoch 9/300
31/31 [==============================] - ETA: 0s - loss: 0.5235 - accuracy: 0.9013 - auc: 0.9630
Epoch 9: accuracy improved from 0.9174 to 0.9266, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 2s 59ms/step - loss: 0.5235 - accuracy: 0.9013 - auc: 0.9630 - val_loss: 0.4686 - val_accuracy: 0.9266 - val_auc: 0.9844 - lr: 9.3816e-04
Epoch 10/300
31/31 [==============================] - ETA: 0s - loss: 0.4884 - accuracy: 0.9166 - auc: 0.9721
Epoch 10: AUC improved from 0.9844 to 0.9885 at same accuracy 0.9266, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 2s 60ms/step - loss: 0.4884 - accuracy: 0.9166 - auc: 0.9721 - val_loss: 0.4365 - val_accuracy: 0.9266 - val_auc: 0.9885 - lr: 9.2217e-04
Epoch 11/300
31/31 [==============================] - 2s 60ms/step - loss: 0.4523 - accuracy: 0.9308 - auc: 0.9856 - val_loss: 0.4388 - val_accuracy: 0.9083 - val_auc: 0.9839 - lr: 9.0452e-04
Epoch 12/300
31/31 [==============================] - ETA: 0s - loss: 0.4234 - accuracy: 0.9603 - auc: 0.9914
Epoch 12: accuracy improved from 0.9266 to 0.9541, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 2s 67ms/step - loss: 0.4234 - accuracy: 0.9603 - auc: 0.9914 - val_loss: 0.4120 - val_accuracy: 0.9541 - val_auc: 0.9929 - lr: 8.8527e-04
Epoch 13/300
31/31 [==============================] - 2s 59ms/step - loss: 0.4234 - accuracy: 0.9573 - auc: 0.9853 - val_loss: 0.4172 - val_accuracy: 0.9358 - val_auc: 0.9895 - lr: 8.6450e-04
Epoch 14/300
31/31 [==============================] - 2s 56ms/step - loss: 0.4157 - accuracy: 0.9613 - auc: 0.9876 - val_loss: 0.4388 - val_accuracy: 0.9174 - val_auc: 0.9882 - lr: 8.4229e-04
Epoch 15/300
31/31 [==============================] - 2s 57ms/step - loss: 0.4235 - accuracy: 0.9532 - auc: 0.9846 - val_loss: 0.4039 - val_accuracy: 0.9450 - val_auc: 0.9900 - lr: 8.1873e-04
Epoch 16/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3886 - accuracy: 0.9705 - auc: 0.9934 - val_loss: 0.4185 - val_accuracy: 0.9358 - val_auc: 0.9915 - lr: 7.9391e-04
Epoch 17/300
31/31 [==============================] - ETA: 0s - loss: 0.3924 - accuracy: 0.9624 - auc: 0.9918
Epoch 17: accuracy improved from 0.9541 to 0.9725, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 2s 73ms/step - loss: 0.3924 - accuracy: 0.9624 - auc: 0.9918 - val_loss: 0.3523 - val_accuracy: 0.9725 - val_auc: 0.9975 - lr: 7.6794e-04
Epoch 18/300
31/31 [==============================] - ETA: 0s - loss: 0.3933 - accuracy: 0.9603 - auc: 0.9901
Epoch 18: accuracy improved from 0.9725 to 0.9908, saving model to models/ALL_fold5_best.h5
31/31 [==============================] - 2s 75ms/step - loss: 0.3933 - accuracy: 0.9603 - auc: 0.9901 - val_loss: 0.3474 - val_accuracy: 0.9908 - val_auc: 0.9949 - lr: 7.4090e-04
Epoch 19/300
31/31 [==============================] - 2s 55ms/step - loss: 0.3675 - accuracy: 0.9756 - auc: 0.9962 - val_loss: 0.3701 - val_accuracy: 0.9633 - val_auc: 0.9963 - lr: 7.1292e-04
Epoch 20/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3845 - accuracy: 0.9715 - auc: 0.9898 - val_loss: 0.3637 - val_accuracy: 0.9817 - val_auc: 0.9965 - lr: 6.8409e-04
Epoch 21/300
31/31 [==============================] - 1s 47ms/step - loss: 0.3633 - accuracy: 0.9817 - auc: 0.9961 - val_loss: 0.3743 - val_accuracy: 0.9633 - val_auc: 0.9961 - lr: 6.5454e-04
Epoch 22/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3714 - accuracy: 0.9736 - auc: 0.9932 - val_loss: 0.3706 - val_accuracy: 0.9541 - val_auc: 0.9963 - lr: 6.2438e-04
Epoch 23/300
31/31 [==============================] - 1s 47ms/step - loss: 0.3599 - accuracy: 0.9786 - auc: 0.9948 - val_loss: 0.4017 - val_accuracy: 0.9541 - val_auc: 0.9932 - lr: 5.9373e-04
Epoch 24/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3560 - accuracy: 0.9817 - auc: 0.9974 - val_loss: 0.3970 - val_accuracy: 0.9450 - val_auc: 0.9965 - lr: 5.6271e-04
Epoch 25/300
31/31 [==============================] - 1s 47ms/step - loss: 0.3590 - accuracy: 0.9797 - auc: 0.9961 - val_loss: 0.3820 - val_accuracy: 0.9633 - val_auc: 0.9971 - lr: 5.3144e-04
Epoch 26/300
31/31 [==============================] - 2s 50ms/step - loss: 0.3563 - accuracy: 0.9797 - auc: 0.9962 - val_loss: 0.3888 - val_accuracy: 0.9541 - val_auc: 0.9963 - lr: 5.0005e-04
Epoch 27/300
31/31 [==============================] - 2s 51ms/step - loss: 0.3434 - accuracy: 0.9858 - auc: 0.9983 - val_loss: 0.4043 - val_accuracy: 0.9358 - val_auc: 0.9919 - lr: 4.6866e-04
Epoch 28/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3561 - accuracy: 0.9797 - auc: 0.9957 - val_loss: 0.4068 - val_accuracy: 0.9541 - val_auc: 0.9949 - lr: 4.3739e-04
Epoch 29/300
31/31 [==============================] - 2s 54ms/step - loss: 0.3333 - accuracy: 0.9858 - auc: 0.9995 - val_loss: 0.4244 - val_accuracy: 0.9450 - val_auc: 0.9944 - lr: 4.0637e-04
Epoch 30/300
31/31 [==============================] - 2s 55ms/step - loss: 0.3623 - accuracy: 0.9797 - auc: 0.9922 - val_loss: 0.3857 - val_accuracy: 0.9541 - val_auc: 0.9956 - lr: 3.7572e-04
Epoch 31/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3329 - accuracy: 0.9908 - auc: 0.9987 - val_loss: 0.4022 - val_accuracy: 0.9358 - val_auc: 0.9953 - lr: 3.4556e-04
Epoch 32/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3366 - accuracy: 0.9878 - auc: 0.9987 - val_loss: 0.3790 - val_accuracy: 0.9450 - val_auc: 0.9956 - lr: 3.1601e-04
Epoch 33/300
31/31 [==============================] - 2s 55ms/step - loss: 0.3339 - accuracy: 0.9908 - auc: 0.9990 - val_loss: 0.3607 - val_accuracy: 0.9633 - val_auc: 0.9966 - lr: 2.8718e-04
Epoch 34/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3374 - accuracy: 0.9878 - auc: 0.9987 - val_loss: 0.3718 - val_accuracy: 0.9633 - val_auc: 0.9959 - lr: 2.5920e-04
Epoch 35/300
31/31 [==============================] - 2s 62ms/step - loss: 0.3599 - accuracy: 0.9776 - auc: 0.9932 - val_loss: 0.3729 - val_accuracy: 0.9633 - val_auc: 0.9968 - lr: 2.3216e-04
Epoch 36/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3298 - accuracy: 0.9908 - auc: 0.9985 - val_loss: 0.3560 - val_accuracy: 0.9633 - val_auc: 0.9978 - lr: 2.0619e-04
Epoch 37/300
31/31 [==============================] - 2s 56ms/step - loss: 0.3363 - accuracy: 0.9827 - auc: 0.9992 - val_loss: 0.3502 - val_accuracy: 0.9633 - val_auc: 0.9986 - lr: 1.8137e-04
Epoch 38/300
31/31 [==============================] - ETA: 0s - loss: 0.3324 - accuracy: 0.9888 - auc: 0.9985
Epoch 38: ReduceLROnPlateau reducing learning rate to 7.890533743193373e-05.
31/31 [==============================] - 2s 57ms/step - loss: 0.3324 - accuracy: 0.9888 - auc: 0.9985 - val_loss: 0.3631 - val_accuracy: 0.9633 - val_auc: 0.9976 - lr: 1.5781e-04
Epoch 39/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3323 - accuracy: 0.9908 - auc: 0.9992 - val_loss: 0.3605 - val_accuracy: 0.9633 - val_auc: 0.9980 - lr: 1.3560e-04
Epoch 40/300
31/31 [==============================] - 2s 62ms/step - loss: 0.3262 - accuracy: 0.9939 - auc: 0.9996 - val_loss: 0.3547 - val_accuracy: 0.9725 - val_auc: 0.9980 - lr: 1.1483e-04
Epoch 41/300
31/31 [==============================] - 2s 56ms/step - loss: 0.3367 - accuracy: 0.9868 - auc: 0.9987 - val_loss: 0.3540 - val_accuracy: 0.9725 - val_auc: 0.9980 - lr: 9.5582e-05
Epoch 42/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3401 - accuracy: 0.9837 - auc: 0.9970 - val_loss: 0.3760 - val_accuracy: 0.9633 - val_auc: 0.9959 - lr: 7.7928e-05
Epoch 43/300
31/31 [==============================] - 2s 56ms/step - loss: 0.3318 - accuracy: 0.9888 - auc: 0.9977 - val_loss: 0.3758 - val_accuracy: 0.9633 - val_auc: 0.9963 - lr: 6.1940e-05
Epoch 44/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3293 - accuracy: 0.9929 - auc: 0.9989 - val_loss: 0.3729 - val_accuracy: 0.9633 - val_auc: 0.9966 - lr: 4.7682e-05
Epoch 45/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3324 - accuracy: 0.9868 - auc: 0.9993 - val_loss: 0.3727 - val_accuracy: 0.9633 - val_auc: 0.9965 - lr: 3.5208e-05
Epoch 46/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3383 - accuracy: 0.9878 - auc: 0.9977 - val_loss: 0.3729 - val_accuracy: 0.9633 - val_auc: 0.9963 - lr: 2.4569e-05
Epoch 47/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3374 - accuracy: 0.9868 - auc: 0.9970 - val_loss: 0.3721 - val_accuracy: 0.9633 - val_auc: 0.9963 - lr: 1.5807e-05
Epoch 48/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3498 - accuracy: 0.9786 - auc: 0.9967 - val_loss: 0.3736 - val_accuracy: 0.9633 - val_auc: 0.9963 - lr: 8.9555e-06
Epoch 49/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3325 - accuracy: 0.9898 - auc: 0.9984 - val_loss: 0.3736 - val_accuracy: 0.9633 - val_auc: 0.9963 - lr: 4.0423e-06
Epoch 50/300
31/31 [==============================] - 2s 55ms/step - loss: 0.3346 - accuracy: 0.9898 - auc: 0.9962 - val_loss: 0.3740 - val_accuracy: 0.9633 - val_auc: 0.9963 - lr: 1.0865e-06
Epoch 51/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3392 - accuracy: 0.9847 - auc: 0.9969 - val_loss: 0.3712 - val_accuracy: 0.9541 - val_auc: 0.9971 - lr: 0.0010
Epoch 52/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3688 - accuracy: 0.9725 - auc: 0.9900 - val_loss: 0.4336 - val_accuracy: 0.9450 - val_auc: 0.9875 - lr: 9.9901e-04
Epoch 53/300
31/31 [==============================] - 2s 56ms/step - loss: 0.3525 - accuracy: 0.9746 - auc: 0.9956 - val_loss: 0.4155 - val_accuracy: 0.9450 - val_auc: 0.9900 - lr: 9.9606e-04
Epoch 54/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3522 - accuracy: 0.9756 - auc: 0.9950 - val_loss: 0.4593 - val_accuracy: 0.9174 - val_auc: 0.9848 - lr: 9.9114e-04
Epoch 55/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3515 - accuracy: 0.9766 - auc: 0.9939 - val_loss: 0.4266 - val_accuracy: 0.9358 - val_auc: 0.9905 - lr: 9.8429e-04
Epoch 56/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3720 - accuracy: 0.9664 - auc: 0.9904 - val_loss: 0.4112 - val_accuracy: 0.9450 - val_auc: 0.9931 - lr: 9.7553e-04
Epoch 57/300
31/31 [==============================] - 2s 58ms/step - loss: 0.3322 - accuracy: 0.9817 - auc: 0.9982 - val_loss: 0.3826 - val_accuracy: 0.9541 - val_auc: 0.9963 - lr: 9.6489e-04
Epoch 58/300
31/31 [==============================] - ETA: 0s - loss: 0.3385 - accuracy: 0.9827 - auc: 0.9962
Epoch 58: ReduceLROnPlateau reducing learning rate to 0.0004762091557495296.
31/31 [==============================] - 2s 61ms/step - loss: 0.3385 - accuracy: 0.9827 - auc: 0.9962 - val_loss: 0.4355 - val_accuracy: 0.9358 - val_auc: 0.9921 - lr: 9.5242e-04
Epoch 59/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3666 - accuracy: 0.9644 - auc: 0.9923 - val_loss: 0.3444 - val_accuracy: 0.9817 - val_auc: 0.9973 - lr: 9.3816e-04
Epoch 60/300
31/31 [==============================] - 2s 61ms/step - loss: 0.3334 - accuracy: 0.9868 - auc: 0.9967 - val_loss: 0.3896 - val_accuracy: 0.9541 - val_auc: 0.9937 - lr: 9.2217e-04
Epoch 61/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3276 - accuracy: 0.9837 - auc: 0.9984 - val_loss: 0.3470 - val_accuracy: 0.9725 - val_auc: 0.9976 - lr: 9.0452e-04
Epoch 62/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3235 - accuracy: 0.9878 - auc: 0.9980 - val_loss: 0.3711 - val_accuracy: 0.9541 - val_auc: 0.9954 - lr: 8.8527e-04
Epoch 63/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3244 - accuracy: 0.9847 - auc: 0.9984 - val_loss: 0.4013 - val_accuracy: 0.9450 - val_auc: 0.9939 - lr: 8.6450e-04
Epoch 64/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3220 - accuracy: 0.9868 - auc: 0.9984 - val_loss: 0.3324 - val_accuracy: 0.9633 - val_auc: 0.9980 - lr: 8.4229e-04
Epoch 65/300
31/31 [==============================] - 2s 64ms/step - loss: 0.3202 - accuracy: 0.9837 - auc: 0.9975 - val_loss: 0.3750 - val_accuracy: 0.9450 - val_auc: 0.9956 - lr: 8.1873e-04
Epoch 66/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3125 - accuracy: 0.9847 - auc: 0.9987 - val_loss: 0.3601 - val_accuracy: 0.9541 - val_auc: 0.9963 - lr: 7.9391e-04
Epoch 67/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3133 - accuracy: 0.9888 - auc: 0.9983 - val_loss: 0.3475 - val_accuracy: 0.9725 - val_auc: 0.9973 - lr: 7.6794e-04
Epoch 68/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3206 - accuracy: 0.9847 - auc: 0.9958 - val_loss: 0.3429 - val_accuracy: 0.9725 - val_auc: 0.9985 - lr: 7.4090e-04
Epoch 69/300
31/31 [==============================] - 2s 62ms/step - loss: 0.3065 - accuracy: 0.9908 - auc: 0.9981 - val_loss: 0.3169 - val_accuracy: 0.9725 - val_auc: 0.9990 - lr: 7.1292e-04
Epoch 70/300
30/31 [============================>.] - ETA: 0s - loss: 0.3136 - accuracy: 0.9917 - auc: 0.9969
Epoch 70: accuracy improved from 0.9908 to 1.0000, saving model to models/ALL_fold5_best.h5

*** ACHIEVED 100% VALIDATION ACCURACY AT EPOCH 70 WITH AUC 1.0000! ***

31/31 [==============================] - 2s 64ms/step - loss: 0.3129 - accuracy: 0.9919 - auc: 0.9970 - val_loss: 0.2825 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 6.8409e-04
Epoch 71/300
31/31 [==============================] - 2s 51ms/step - loss: 0.2978 - accuracy: 0.9949 - auc: 0.9994 - val_loss: 0.3099 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 6.5454e-04
Epoch 72/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3121 - accuracy: 0.9837 - auc: 0.9968 - val_loss: 0.3621 - val_accuracy: 0.9541 - val_auc: 0.9956 - lr: 6.2438e-04
Epoch 73/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3059 - accuracy: 0.9898 - auc: 0.9974 - val_loss: 0.3483 - val_accuracy: 0.9633 - val_auc: 0.9975 - lr: 5.9373e-04
Epoch 74/300
31/31 [==============================] - 2s 49ms/step - loss: 0.2970 - accuracy: 0.9939 - auc: 0.9995 - val_loss: 0.3176 - val_accuracy: 0.9725 - val_auc: 0.9985 - lr: 5.6271e-04
Epoch 75/300
31/31 [==============================] - 1s 48ms/step - loss: 0.2916 - accuracy: 0.9959 - auc: 0.9999 - val_loss: 0.3202 - val_accuracy: 0.9633 - val_auc: 0.9980 - lr: 5.3144e-04
Epoch 76/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3137 - accuracy: 0.9858 - auc: 0.9967 - val_loss: 0.3456 - val_accuracy: 0.9633 - val_auc: 0.9959 - lr: 5.0005e-04
Epoch 77/300
31/31 [==============================] - 1s 47ms/step - loss: 0.2980 - accuracy: 0.9898 - auc: 0.9992 - val_loss: 0.3451 - val_accuracy: 0.9633 - val_auc: 0.9966 - lr: 4.6866e-04
Epoch 78/300
31/31 [==============================] - 2s 52ms/step - loss: 0.2934 - accuracy: 0.9929 - auc: 0.9993 - val_loss: 0.3149 - val_accuracy: 0.9817 - val_auc: 0.9986 - lr: 4.3739e-04
Epoch 79/300
31/31 [==============================] - 2s 50ms/step - loss: 0.2901 - accuracy: 0.9919 - auc: 0.9998 - val_loss: 0.2821 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 4.0637e-04
Epoch 80/300
31/31 [==============================] - 2s 56ms/step - loss: 0.2917 - accuracy: 0.9919 - auc: 0.9998 - val_loss: 0.2964 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 3.7572e-04
Epoch 81/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2855 - accuracy: 0.9949 - auc: 0.9999 - val_loss: 0.3055 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 3.4556e-04
Epoch 82/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3009 - accuracy: 0.9898 - auc: 0.9974 - val_loss: 0.2944 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 3.1601e-04
Epoch 83/300
31/31 [==============================] - 2s 56ms/step - loss: 0.2908 - accuracy: 0.9949 - auc: 0.9993 - val_loss: 0.2892 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 2.8718e-04
Epoch 84/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3020 - accuracy: 0.9868 - auc: 0.9977 - val_loss: 0.2880 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 2.5920e-04
Epoch 85/300
31/31 [==============================] - 2s 60ms/step - loss: 0.2845 - accuracy: 0.9959 - auc: 0.9999 - val_loss: 0.2900 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 2.3216e-04
Epoch 86/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2859 - accuracy: 0.9949 - auc: 0.9999 - val_loss: 0.2891 - val_accuracy: 0.9908 - val_auc: 0.9992 - lr: 2.0619e-04
Epoch 87/300
31/31 [==============================] - 2s 59ms/step - loss: 0.2853 - accuracy: 0.9959 - auc: 0.9999 - val_loss: 0.2874 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 1.8137e-04
Epoch 88/300
31/31 [==============================] - 2s 60ms/step - loss: 0.2855 - accuracy: 0.9949 - auc: 0.9995 - val_loss: 0.2871 - val_accuracy: 0.9908 - val_auc: 0.9992 - lr: 1.5781e-04
Epoch 89/300
31/31 [==============================] - 2s 64ms/step - loss: 0.2979 - accuracy: 0.9888 - auc: 0.9980 - val_loss: 0.2907 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 1.3560e-04
Epoch 90/300
31/31 [==============================] - 2s 62ms/step - loss: 0.2822 - accuracy: 0.9949 - auc: 0.9999 - val_loss: 0.2901 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 1.1483e-04
Epoch 91/300
31/31 [==============================] - 2s 60ms/step - loss: 0.2881 - accuracy: 0.9929 - auc: 0.9995 - val_loss: 0.2891 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 9.5582e-05
Epoch 92/300
31/31 [==============================] - 2s 57ms/step - loss: 0.2779 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2905 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 7.7928e-05
Epoch 93/300
31/31 [==============================] - 2s 62ms/step - loss: 0.2826 - accuracy: 0.9969 - auc: 0.9999 - val_loss: 0.2866 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 6.1940e-05
Epoch 94/300
31/31 [==============================] - 2s 63ms/step - loss: 0.2785 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2843 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 4.7682e-05
Epoch 95/300
31/31 [==============================] - 2s 64ms/step - loss: 0.2925 - accuracy: 0.9919 - auc: 0.9983 - val_loss: 0.2873 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 3.5208e-05
Epoch 96/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2881 - accuracy: 0.9939 - auc: 0.9991 - val_loss: 0.2880 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 2.4569e-05
Epoch 97/300
31/31 [==============================] - 2s 61ms/step - loss: 0.2802 - accuracy: 0.9969 - auc: 0.9998 - val_loss: 0.2892 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 1.5807e-05
Epoch 98/300
31/31 [==============================] - 2s 63ms/step - loss: 0.2772 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2888 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 8.9555e-06
Epoch 99/300
31/31 [==============================] - ETA: 0s - loss: 0.2846 - accuracy: 0.9939 - auc: 0.9997
Epoch 99: ReduceLROnPlateau reducing learning rate to 2.0211275568726705e-06.
31/31 [==============================] - 2s 62ms/step - loss: 0.2846 - accuracy: 0.9939 - auc: 0.9997 - val_loss: 0.2896 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 4.0423e-06
Epoch 100/300
31/31 [==============================] - 2s 61ms/step - loss: 0.2761 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2901 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 1.0865e-06
Epoch 101/300
31/31 [==============================] - 2s 63ms/step - loss: 0.3053 - accuracy: 0.9858 - auc: 0.9960 - val_loss: 0.3643 - val_accuracy: 0.9633 - val_auc: 0.9956 - lr: 0.0010
Epoch 102/300
31/31 [==============================] - 2s 57ms/step - loss: 0.3064 - accuracy: 0.9868 - auc: 0.9956 - val_loss: 0.2739 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 9.9901e-04
Epoch 103/300
31/31 [==============================] - ETA: 0s - loss: 0.3014 - accuracy: 0.9817 - auc: 0.9966
Epoch 103: AUC improved from 1.0000 to 1.0000 at same accuracy 1.0000, saving model to models/ALL_fold5_best.h5

*** ACHIEVED 100% VALIDATION ACCURACY AT EPOCH 103 WITH AUC 1.0000! ***

31/31 [==============================] - 2s 66ms/step - loss: 0.3014 - accuracy: 0.9817 - auc: 0.9966 - val_loss: 0.2678 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 9.9606e-04
Epoch 104/300
31/31 [==============================] - 2s 65ms/step - loss: 0.3141 - accuracy: 0.9776 - auc: 0.9956 - val_loss: 0.3948 - val_accuracy: 0.9450 - val_auc: 0.9888 - lr: 9.9114e-04
Epoch 105/300
31/31 [==============================] - 2s 60ms/step - loss: 0.3091 - accuracy: 0.9837 - auc: 0.9958 - val_loss: 0.3148 - val_accuracy: 0.9725 - val_auc: 0.9990 - lr: 9.8429e-04
Epoch 106/300
31/31 [==============================] - 2s 57ms/step - loss: 0.2958 - accuracy: 0.9858 - auc: 0.9975 - val_loss: 0.3783 - val_accuracy: 0.9450 - val_auc: 0.9963 - lr: 9.7553e-04
Epoch 107/300
31/31 [==============================] - 2s 59ms/step - loss: 0.3111 - accuracy: 0.9817 - auc: 0.9934 - val_loss: 0.3144 - val_accuracy: 0.9725 - val_auc: 0.9961 - lr: 9.6489e-04
Epoch 108/300
31/31 [==============================] - 2s 59ms/step - loss: 0.2794 - accuracy: 0.9939 - auc: 0.9994 - val_loss: 0.3024 - val_accuracy: 0.9817 - val_auc: 0.9975 - lr: 9.5242e-04
Epoch 109/300
31/31 [==============================] - 2s 65ms/step - loss: 0.2737 - accuracy: 0.9969 - auc: 0.9998 - val_loss: 0.2823 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 9.3816e-04
Epoch 110/300
31/31 [==============================] - 2s 61ms/step - loss: 0.2804 - accuracy: 0.9919 - auc: 0.9983 - val_loss: 0.3105 - val_accuracy: 0.9725 - val_auc: 0.9981 - lr: 9.2217e-04
Epoch 111/300
31/31 [==============================] - 2s 62ms/step - loss: 0.2800 - accuracy: 0.9888 - auc: 0.9989 - val_loss: 0.3071 - val_accuracy: 0.9725 - val_auc: 0.9990 - lr: 9.0452e-04
Epoch 112/300
31/31 [==============================] - 2s 51ms/step - loss: 0.2895 - accuracy: 0.9858 - auc: 0.9952 - val_loss: 0.2522 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 8.8527e-04
Epoch 113/300
31/31 [==============================] - 2s 50ms/step - loss: 0.2917 - accuracy: 0.9868 - auc: 0.9950 - val_loss: 0.2651 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 8.6450e-04
Epoch 114/300
31/31 [==============================] - 2s 51ms/step - loss: 0.2783 - accuracy: 0.9898 - auc: 0.9981 - val_loss: 0.2496 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 8.4229e-04
Epoch 115/300
31/31 [==============================] - 1s 47ms/step - loss: 0.2832 - accuracy: 0.9888 - auc: 0.9959 - val_loss: 0.2446 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 8.1873e-04
Epoch 116/300
31/31 [==============================] - 2s 49ms/step - loss: 0.2790 - accuracy: 0.9878 - auc: 0.9981 - val_loss: 0.2528 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 7.9391e-04
Epoch 117/300
31/31 [==============================] - 1s 47ms/step - loss: 0.2608 - accuracy: 0.9969 - auc: 0.9999 - val_loss: 0.2672 - val_accuracy: 0.9908 - val_auc: 0.9985 - lr: 7.6794e-04
Epoch 118/300
31/31 [==============================] - 1s 49ms/step - loss: 0.2680 - accuracy: 0.9898 - auc: 0.9985 - val_loss: 0.2466 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 7.4090e-04
Epoch 119/300
31/31 [==============================] - 2s 54ms/step - loss: 0.2716 - accuracy: 0.9898 - auc: 0.9975 - val_loss: 0.2605 - val_accuracy: 0.9908 - val_auc: 0.9998 - lr: 7.1292e-04
Epoch 120/300
31/31 [==============================] - 2s 50ms/step - loss: 0.2703 - accuracy: 0.9908 - auc: 0.9986 - val_loss: 0.2408 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 6.8409e-04
Epoch 121/300
31/31 [==============================] - 2s 57ms/step - loss: 0.2651 - accuracy: 0.9939 - auc: 0.9978 - val_loss: 0.2373 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 6.5454e-04
Epoch 122/300
31/31 [==============================] - 2s 62ms/step - loss: 0.2641 - accuracy: 0.9898 - auc: 0.9993 - val_loss: 0.2370 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 6.2438e-04
Epoch 123/300
31/31 [==============================] - 2s 56ms/step - loss: 0.2794 - accuracy: 0.9858 - auc: 0.9962 - val_loss: 0.2497 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 5.9373e-04
Epoch 124/300
31/31 [==============================] - 2s 59ms/step - loss: 0.2550 - accuracy: 0.9959 - auc: 0.9999 - val_loss: 0.2447 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 5.6271e-04
Epoch 125/300
31/31 [==============================] - 2s 58ms/step - loss: 0.2708 - accuracy: 0.9898 - auc: 0.9962 - val_loss: 0.2559 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 5.3144e-04
Epoch 126/300
31/31 [==============================] - 2s 61ms/step - loss: 0.2550 - accuracy: 0.9959 - auc: 0.9998 - val_loss: 0.2349 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 5.0005e-04
Epoch 127/300
31/31 [==============================] - 2s 60ms/step - loss: 0.2489 - accuracy: 0.9980 - auc: 0.9999 - val_loss: 0.2362 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 4.6866e-04
Epoch 128/300
31/31 [==============================] - 2s 57ms/step - loss: 0.2560 - accuracy: 0.9939 - auc: 0.9995 - val_loss: 0.2348 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 4.3739e-04
Epoch 129/300
31/31 [==============================] - 2s 57ms/step - loss: 0.2453 - accuracy: 1.0000 - auc: 1.0000 - val_loss: 0.2414 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 4.0637e-04
Epoch 130/300
31/31 [==============================] - 2s 61ms/step - loss: 0.2522 - accuracy: 0.9939 - auc: 0.9995 - val_loss: 0.2330 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 3.7572e-04
Epoch 130: early stopping

Restoring best model from epoch 103 with accuracy 1.0000 and AUC 1.0000

--- Fold 5 Results (threshold=0.5) ---
**ACCURACY: 1.0000**
AUC: 1.0000
Sensitivity (Recall): 1.0000
Precision: 1.0000
F1-Score: 1.0000
Specificity: 1.0000

*** ACHIEVED 100% ACCURACY ON FOLD 5! ***

============================================================
FOLD 6/10
============================================================

Training fold 6 (selecting best model by accuracy, then AUC)...
Epoch 1/300
30/31 [============================>.] - ETA: 0s - loss: 0.8976 - accuracy: 0.5448 - auc: 0.5845
Epoch 1: accuracy improved from -inf to 0.7431, saving model to models/ALL_fold6_best.h5
31/31 [==============================] - 12s 94ms/step - loss: 0.8973 - accuracy: 0.5473 - auc: 0.5877 - val_loss: 0.8109 - val_accuracy: 0.7431 - val_auc: 0.8345 - lr: 0.0010
Epoch 2/300
31/31 [==============================] - ETA: 0s - loss: 0.8028 - accuracy: 0.6429 - auc: 0.7275
Epoch 2: accuracy improved from 0.7431 to 0.7890, saving model to models/ALL_fold6_best.h5
31/31 [==============================] - 2s 62ms/step - loss: 0.8028 - accuracy: 0.6429 - auc: 0.7275 - val_loss: 0.7608 - val_accuracy: 0.7890 - val_auc: 0.8802 - lr: 9.9901e-04
Epoch 3/300
31/31 [==============================] - 2s 59ms/step - loss: 0.7646 - accuracy: 0.7101 - auc: 0.7729 - val_loss: 0.7393 - val_accuracy: 0.7798 - val_auc: 0.9055 - lr: 9.9606e-04
Epoch 4/300
31/31 [==============================] - 2s 61ms/step - loss: 0.7067 - accuracy: 0.7579 - auc: 0.8441 - val_loss: 0.7200 - val_accuracy: 0.7798 - val_auc: 0.9317 - lr: 9.9114e-04
Epoch 5/300
31/31 [==============================] - 2s 58ms/step - loss: 0.6699 - accuracy: 0.7965 - auc: 0.8850 - val_loss: 0.6820 - val_accuracy: 0.7706 - val_auc: 0.9545 - lr: 9.8429e-04
Epoch 6/300
30/31 [============================>.] - ETA: 0s - loss: 0.6208 - accuracy: 0.8427 - auc: 0.9218
Epoch 6: accuracy improved from 0.7890 to 0.8716, saving model to models/ALL_fold6_best.h5
31/31 [==============================] - 2s 64ms/step - loss: 0.6202 - accuracy: 0.8433 - auc: 0.9221 - val_loss: 0.5949 - val_accuracy: 0.8716 - val_auc: 0.9706 - lr: 9.7553e-04
Epoch 7/300
31/31 [==============================] - 2s 59ms/step - loss: 0.5683 - accuracy: 0.8749 - auc: 0.9449 - val_loss: 0.5497 - val_accuracy: 0.8532 - val_auc: 0.9780 - lr: 9.6489e-04
Epoch 8/300
31/31 [==============================] - ETA: 0s - loss: 0.5229 - accuracy: 0.9115 - auc: 0.9676
Epoch 8: accuracy improved from 0.8716 to 0.9083, saving model to models/ALL_fold6_best.h5
31/31 [==============================] - 2s 61ms/step - loss: 0.5229 - accuracy: 0.9115 - auc: 0.9676 - val_loss: 0.4897 - val_accuracy: 0.9083 - val_auc: 0.9844 - lr: 9.5242e-04
Epoch 9/300
30/31 [============================>.] - ETA: 0s - loss: 0.4895 - accuracy: 0.9281 - auc: 0.9741
Epoch 9: accuracy improved from 0.9083 to 0.9266, saving model to models/ALL_fold6_best.h5
31/31 [==============================] - 2s 56ms/step - loss: 0.4892 - accuracy: 0.9268 - auc: 0.9746 - val_loss: 0.4440 - val_accuracy: 0.9266 - val_auc: 0.9892 - lr: 9.3816e-04
Epoch 10/300
31/31 [==============================] - ETA: 0s - loss: 0.4668 - accuracy: 0.9369 - auc: 0.9786
Epoch 10: accuracy improved from 0.9266 to 0.9358, saving model to models/ALL_fold6_best.h5
31/31 [==============================] - 2s 54ms/step - loss: 0.4668 - accuracy: 0.9369 - auc: 0.9786 - val_loss: 0.4205 - val_accuracy: 0.9358 - val_auc: 0.9905 - lr: 9.2217e-04
Epoch 11/300
31/31 [==============================] - ETA: 0s - loss: 0.4588 - accuracy: 0.9379 - auc: 0.9772
Epoch 11: AUC improved from 0.9905 to 0.9959 at same accuracy 0.9358, saving model to models/ALL_fold6_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.4588 - accuracy: 0.9379 - auc: 0.9772 - val_loss: 0.3942 - val_accuracy: 0.9358 - val_auc: 0.9959 - lr: 9.0452e-04
Epoch 12/300
30/31 [============================>.] - ETA: 0s - loss: 0.4396 - accuracy: 0.9490 - auc: 0.9816
Epoch 12: accuracy improved from 0.9358 to 0.9633, saving model to models/ALL_fold6_best.h5
31/31 [==============================] - 2s 48ms/step - loss: 0.4378 - accuracy: 0.9502 - auc: 0.9822 - val_loss: 0.3893 - val_accuracy: 0.9633 - val_auc: 0.9924 - lr: 8.8527e-04
Epoch 13/300
31/31 [==============================] - ETA: 0s - loss: 0.4053 - accuracy: 0.9563 - auc: 0.9906
Epoch 13: accuracy improved from 0.9633 to 0.9725, saving model to models/ALL_fold6_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.4053 - accuracy: 0.9563 - auc: 0.9906 - val_loss: 0.3514 - val_accuracy: 0.9725 - val_auc: 0.9983 - lr: 8.6450e-04
Epoch 14/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3965 - accuracy: 0.9664 - auc: 0.9912 - val_loss: 0.3601 - val_accuracy: 0.9633 - val_auc: 0.9958 - lr: 8.4229e-04
Epoch 15/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3845 - accuracy: 0.9756 - auc: 0.9924 - val_loss: 0.3687 - val_accuracy: 0.9633 - val_auc: 0.9981 - lr: 8.1873e-04
Epoch 16/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3889 - accuracy: 0.9695 - auc: 0.9907 - val_loss: 0.3864 - val_accuracy: 0.9633 - val_auc: 0.9939 - lr: 7.9391e-04
Epoch 17/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3682 - accuracy: 0.9797 - auc: 0.9946 - val_loss: 0.3510 - val_accuracy: 0.9725 - val_auc: 0.9976 - lr: 7.6794e-04
Epoch 18/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3871 - accuracy: 0.9664 - auc: 0.9898 - val_loss: 0.3814 - val_accuracy: 0.9541 - val_auc: 0.9975 - lr: 7.4090e-04
Epoch 19/300
31/31 [==============================] - ETA: 0s - loss: 0.3554 - accuracy: 0.9827 - auc: 0.9964
Epoch 19: accuracy improved from 0.9725 to 0.9817, saving model to models/ALL_fold6_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.3554 - accuracy: 0.9827 - auc: 0.9964 - val_loss: 0.3436 - val_accuracy: 0.9817 - val_auc: 0.9971 - lr: 7.1292e-04
Epoch 20/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3868 - accuracy: 0.9674 - auc: 0.9907 - val_loss: 0.3733 - val_accuracy: 0.9633 - val_auc: 0.9936 - lr: 6.8409e-04
Epoch 21/300
31/31 [==============================] - ETA: 0s - loss: 0.3588 - accuracy: 0.9786 - auc: 0.9956
Epoch 21: AUC improved from 0.9971 to 0.9973 at same accuracy 0.9817, saving model to models/ALL_fold6_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.3588 - accuracy: 0.9786 - auc: 0.9956 - val_loss: 0.3432 - val_accuracy: 0.9817 - val_auc: 0.9973 - lr: 6.5454e-04
Epoch 22/300
30/31 [============================>.] - ETA: 0s - loss: 0.3551 - accuracy: 0.9740 - auc: 0.9974
Epoch 22: AUC improved from 0.9973 to 0.9992 at same accuracy 0.9817, saving model to models/ALL_fold6_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.3541 - accuracy: 0.9746 - auc: 0.9975 - val_loss: 0.3340 - val_accuracy: 0.9817 - val_auc: 0.9992 - lr: 6.2438e-04
Epoch 23/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3487 - accuracy: 0.9807 - auc: 0.9978 - val_loss: 0.3397 - val_accuracy: 0.9817 - val_auc: 0.9986 - lr: 5.9373e-04
Epoch 24/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3611 - accuracy: 0.9756 - auc: 0.9944 - val_loss: 0.3424 - val_accuracy: 0.9725 - val_auc: 0.9990 - lr: 5.6271e-04
Epoch 25/300
31/31 [==============================] - ETA: 0s - loss: 0.3557 - accuracy: 0.9736 - auc: 0.9967
Epoch 25: accuracy improved from 0.9817 to 1.0000, saving model to models/ALL_fold6_best.h5

*** ACHIEVED 100% VALIDATION ACCURACY AT EPOCH 25 WITH AUC 1.0000! ***

31/31 [==============================] - 1s 48ms/step - loss: 0.3557 - accuracy: 0.9736 - auc: 0.9967 - val_loss: 0.3077 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 5.3144e-04
Epoch 26/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3438 - accuracy: 0.9847 - auc: 0.9971 - val_loss: 0.3231 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 5.0005e-04
Epoch 27/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3394 - accuracy: 0.9868 - auc: 0.9972 - val_loss: 0.3408 - val_accuracy: 0.9725 - val_auc: 0.9986 - lr: 4.6866e-04
Epoch 28/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3312 - accuracy: 0.9878 - auc: 0.9992 - val_loss: 0.3056 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 4.3739e-04
Epoch 29/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3384 - accuracy: 0.9868 - auc: 0.9972 - val_loss: 0.3351 - val_accuracy: 0.9633 - val_auc: 0.9983 - lr: 4.0637e-04
Epoch 30/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3471 - accuracy: 0.9847 - auc: 0.9942 - val_loss: 0.3244 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 3.7572e-04
Epoch 31/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3373 - accuracy: 0.9858 - auc: 0.9970 - val_loss: 0.3196 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 3.4556e-04
Epoch 32/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3244 - accuracy: 0.9949 - auc: 0.9998 - val_loss: 0.3160 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 3.1601e-04
Epoch 33/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3319 - accuracy: 0.9908 - auc: 0.9987 - val_loss: 0.3184 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 2.8718e-04
Epoch 34/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3249 - accuracy: 0.9919 - auc: 0.9982 - val_loss: 0.3260 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 2.5920e-04
Epoch 35/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3350 - accuracy: 0.9858 - auc: 0.9981 - val_loss: 0.3139 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 2.3216e-04
Epoch 36/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3297 - accuracy: 0.9868 - auc: 0.9989 - val_loss: 0.3138 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 2.0619e-04
Epoch 37/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3241 - accuracy: 0.9919 - auc: 0.9991 - val_loss: 0.3234 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 1.8137e-04
Epoch 38/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3198 - accuracy: 0.9908 - auc: 0.9997 - val_loss: 0.3317 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 1.5781e-04
Epoch 39/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3161 - accuracy: 0.9949 - auc: 0.9992 - val_loss: 0.3264 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 1.3560e-04
Epoch 40/300
31/31 [==============================] - 1s 48ms/step - loss: 0.3384 - accuracy: 0.9837 - auc: 0.9970 - val_loss: 0.3154 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 1.1483e-04
Epoch 41/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3257 - accuracy: 0.9908 - auc: 0.9983 - val_loss: 0.3173 - val_accuracy: 0.9817 - val_auc: 0.9992 - lr: 9.5582e-05
Epoch 42/300
31/31 [==============================] - 1s 41ms/step - loss: 0.3213 - accuracy: 0.9939 - auc: 0.9990 - val_loss: 0.3132 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 7.7928e-05
Epoch 43/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3285 - accuracy: 0.9847 - auc: 0.9980 - val_loss: 0.3094 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 6.1940e-05
Epoch 44/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3202 - accuracy: 0.9919 - auc: 0.9993 - val_loss: 0.3092 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 4.7682e-05
Epoch 45/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3180 - accuracy: 0.9919 - auc: 0.9997 - val_loss: 0.3098 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 3.5208e-05
Epoch 46/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3231 - accuracy: 0.9898 - auc: 0.9994 - val_loss: 0.3122 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 2.4569e-05
Epoch 47/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3275 - accuracy: 0.9908 - auc: 0.9978 - val_loss: 0.3153 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 1.5807e-05
Epoch 48/300
30/31 [============================>.] - ETA: 0s - loss: 0.3334 - accuracy: 0.9854 - auc: 0.9984
Epoch 48: ReduceLROnPlateau reducing learning rate to 4.477744369069114e-06.
31/31 [==============================] - 1s 44ms/step - loss: 0.3411 - accuracy: 0.9817 - auc: 0.9974 - val_loss: 0.3167 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 8.9555e-06
Epoch 49/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3230 - accuracy: 0.9919 - auc: 0.9994 - val_loss: 0.3169 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 4.0423e-06
Epoch 50/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3264 - accuracy: 0.9888 - auc: 0.9981 - val_loss: 0.3163 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 1.0865e-06
Epoch 51/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3497 - accuracy: 0.9766 - auc: 0.9942 - val_loss: 0.3491 - val_accuracy: 0.9725 - val_auc: 0.9954 - lr: 0.0010
Epoch 52/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3450 - accuracy: 0.9776 - auc: 0.9957 - val_loss: 0.3845 - val_accuracy: 0.9633 - val_auc: 0.9915 - lr: 9.9901e-04
Epoch 53/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3490 - accuracy: 0.9736 - auc: 0.9951 - val_loss: 0.3322 - val_accuracy: 0.9817 - val_auc: 0.9956 - lr: 9.9606e-04
Epoch 54/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3445 - accuracy: 0.9766 - auc: 0.9960 - val_loss: 0.3635 - val_accuracy: 0.9633 - val_auc: 0.9980 - lr: 9.9114e-04
Epoch 55/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3592 - accuracy: 0.9746 - auc: 0.9910 - val_loss: 0.3582 - val_accuracy: 0.9541 - val_auc: 1.0000 - lr: 9.8429e-04
Epoch 56/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3421 - accuracy: 0.9776 - auc: 0.9958 - val_loss: 0.2983 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 9.7553e-04
Epoch 57/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3216 - accuracy: 0.9868 - auc: 0.9987 - val_loss: 0.3075 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 9.6489e-04
Epoch 58/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3402 - accuracy: 0.9756 - auc: 0.9951 - val_loss: 0.3447 - val_accuracy: 0.9633 - val_auc: 0.9983 - lr: 9.5242e-04
Epoch 59/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3257 - accuracy: 0.9837 - auc: 0.9976 - val_loss: 0.3618 - val_accuracy: 0.9633 - val_auc: 0.9961 - lr: 9.3816e-04
Epoch 60/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3200 - accuracy: 0.9888 - auc: 0.9979 - val_loss: 0.3502 - val_accuracy: 0.9541 - val_auc: 0.9966 - lr: 9.2217e-04
Epoch 61/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3239 - accuracy: 0.9837 - auc: 0.9962 - val_loss: 0.3213 - val_accuracy: 0.9817 - val_auc: 0.9986 - lr: 9.0452e-04
Epoch 62/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3407 - accuracy: 0.9766 - auc: 0.9933 - val_loss: 0.3231 - val_accuracy: 0.9725 - val_auc: 0.9983 - lr: 8.8527e-04
Epoch 63/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3194 - accuracy: 0.9888 - auc: 0.9975 - val_loss: 0.3217 - val_accuracy: 0.9817 - val_auc: 0.9983 - lr: 8.6450e-04
Epoch 64/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3246 - accuracy: 0.9858 - auc: 0.9960 - val_loss: 0.2873 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 8.4229e-04
Epoch 65/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3141 - accuracy: 0.9888 - auc: 0.9972 - val_loss: 0.3055 - val_accuracy: 0.9908 - val_auc: 0.9990 - lr: 8.1873e-04
Epoch 66/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3278 - accuracy: 0.9766 - auc: 0.9927 - val_loss: 0.3125 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 7.9391e-04
Epoch 67/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3227 - accuracy: 0.9817 - auc: 0.9961 - val_loss: 0.3511 - val_accuracy: 0.9541 - val_auc: 0.9949 - lr: 7.6794e-04
Epoch 68/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3033 - accuracy: 0.9929 - auc: 0.9989 - val_loss: 0.3208 - val_accuracy: 0.9725 - val_auc: 0.9985 - lr: 7.4090e-04
Epoch 69/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2927 - accuracy: 0.9949 - auc: 0.9993 - val_loss: 0.3093 - val_accuracy: 0.9817 - val_auc: 0.9986 - lr: 7.1292e-04
Epoch 70/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2988 - accuracy: 0.9908 - auc: 0.9989 - val_loss: 0.2891 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 6.8409e-04
Epoch 71/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2983 - accuracy: 0.9929 - auc: 0.9982 - val_loss: 0.3071 - val_accuracy: 0.9817 - val_auc: 0.9992 - lr: 6.5454e-04
Epoch 72/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3084 - accuracy: 0.9888 - auc: 0.9963 - val_loss: 0.3378 - val_accuracy: 0.9541 - val_auc: 0.9968 - lr: 6.2438e-04
Epoch 73/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2896 - accuracy: 0.9949 - auc: 0.9996 - val_loss: 0.3073 - val_accuracy: 0.9817 - val_auc: 0.9983 - lr: 5.9373e-04
Epoch 74/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2869 - accuracy: 0.9949 - auc: 0.9997 - val_loss: 0.3102 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 5.6271e-04
Epoch 75/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2823 - accuracy: 0.9990 - auc: 0.9997 - val_loss: 0.3020 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 5.3144e-04
Epoch 76/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2914 - accuracy: 0.9929 - auc: 0.9990 - val_loss: 0.3047 - val_accuracy: 0.9725 - val_auc: 0.9990 - lr: 5.0005e-04
Epoch 77/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2896 - accuracy: 0.9919 - auc: 0.9991 - val_loss: 0.3052 - val_accuracy: 0.9725 - val_auc: 0.9985 - lr: 4.6866e-04
Epoch 78/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2907 - accuracy: 0.9908 - auc: 0.9997 - val_loss: 0.3056 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 4.3739e-04
Epoch 79/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2812 - accuracy: 0.9959 - auc: 0.9999 - val_loss: 0.3007 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 4.0637e-04
Epoch 80/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2793 - accuracy: 0.9959 - auc: 0.9997 - val_loss: 0.3186 - val_accuracy: 0.9725 - val_auc: 0.9990 - lr: 3.7572e-04
Epoch 81/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2754 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.3240 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 3.4556e-04
Epoch 82/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2807 - accuracy: 0.9949 - auc: 0.9999 - val_loss: 0.3212 - val_accuracy: 0.9725 - val_auc: 0.9986 - lr: 3.1601e-04
Epoch 83/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2961 - accuracy: 0.9888 - auc: 0.9971 - val_loss: 0.3005 - val_accuracy: 0.9725 - val_auc: 0.9988 - lr: 2.8718e-04
Epoch 84/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2810 - accuracy: 0.9959 - auc: 0.9994 - val_loss: 0.2869 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 2.5920e-04
Epoch 85/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2868 - accuracy: 0.9908 - auc: 0.9993 - val_loss: 0.2943 - val_accuracy: 0.9817 - val_auc: 0.9992 - lr: 2.3216e-04
Epoch 85: early stopping

Restoring best model from epoch 25 with accuracy 1.0000 and AUC 1.0000

--- Fold 6 Results (threshold=0.5) ---
**ACCURACY: 1.0000**
AUC: 1.0000
Sensitivity (Recall): 1.0000
Precision: 1.0000
F1-Score: 1.0000
Specificity: 1.0000

*** ACHIEVED 100% ACCURACY ON FOLD 6! ***

============================================================
FOLD 7/10
============================================================

Training fold 7 (selecting best model by accuracy, then AUC)...
Epoch 1/300
31/31 [==============================] - ETA: 0s - loss: 0.9337 - accuracy: 0.5585 - auc: 0.5747
Epoch 1: accuracy improved from -inf to 0.8257, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 10s 87ms/step - loss: 0.9337 - accuracy: 0.5585 - auc: 0.5747 - val_loss: 0.8113 - val_accuracy: 0.8257 - val_auc: 0.8673 - lr: 0.0010
Epoch 2/300
30/31 [============================>.] - ETA: 0s - loss: 0.8428 - accuracy: 0.6344 - auc: 0.6831
Epoch 2: accuracy improved from 0.8257 to 0.8440, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.8416 - accuracy: 0.6348 - auc: 0.6856 - val_loss: 0.7415 - val_accuracy: 0.8440 - val_auc: 0.9263 - lr: 9.9901e-04
Epoch 3/300
30/31 [============================>.] - ETA: 0s - loss: 0.7685 - accuracy: 0.6823 - auc: 0.7619
Epoch 3: accuracy improved from 0.8440 to 0.8532, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.7689 - accuracy: 0.6826 - auc: 0.7613 - val_loss: 0.7162 - val_accuracy: 0.8532 - val_auc: 0.9618 - lr: 9.9606e-04
Epoch 4/300
31/31 [==============================] - ETA: 0s - loss: 0.7134 - accuracy: 0.7386 - auc: 0.8318
Epoch 4: accuracy improved from 0.8532 to 0.8716, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 1s 49ms/step - loss: 0.7134 - accuracy: 0.7386 - auc: 0.8318 - val_loss: 0.6404 - val_accuracy: 0.8716 - val_auc: 0.9730 - lr: 9.9114e-04
Epoch 5/300
31/31 [==============================] - ETA: 0s - loss: 0.6727 - accuracy: 0.7731 - auc: 0.8690
Epoch 5: accuracy improved from 0.8716 to 0.8899, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.6727 - accuracy: 0.7731 - auc: 0.8690 - val_loss: 0.5817 - val_accuracy: 0.8899 - val_auc: 0.9848 - lr: 9.8429e-04
Epoch 6/300
31/31 [==============================] - ETA: 0s - loss: 0.6191 - accuracy: 0.8169 - auc: 0.9094
Epoch 6: accuracy improved from 0.8899 to 0.9083, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 2s 51ms/step - loss: 0.6191 - accuracy: 0.8169 - auc: 0.9094 - val_loss: 0.5223 - val_accuracy: 0.9083 - val_auc: 0.9885 - lr: 9.7553e-04
Epoch 7/300
31/31 [==============================] - ETA: 0s - loss: 0.5857 - accuracy: 0.8708 - auc: 0.9343
Epoch 7: accuracy improved from 0.9083 to 0.9450, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.5857 - accuracy: 0.8708 - auc: 0.9343 - val_loss: 0.4794 - val_accuracy: 0.9450 - val_auc: 0.9917 - lr: 9.6489e-04
Epoch 8/300
31/31 [==============================] - ETA: 0s - loss: 0.5367 - accuracy: 0.8911 - auc: 0.9556
Epoch 8: AUC improved from 0.9917 to 0.9919 at same accuracy 0.9450, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.5367 - accuracy: 0.8911 - auc: 0.9556 - val_loss: 0.4565 - val_accuracy: 0.9450 - val_auc: 0.9919 - lr: 9.5242e-04
Epoch 9/300
30/31 [============================>.] - ETA: 0s - loss: 0.4881 - accuracy: 0.9229 - auc: 0.9775
Epoch 9: accuracy improved from 0.9450 to 0.9541, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.4856 - accuracy: 0.9247 - auc: 0.9784 - val_loss: 0.4273 - val_accuracy: 0.9541 - val_auc: 0.9941 - lr: 9.3816e-04
Epoch 10/300
31/31 [==============================] - 1s 44ms/step - loss: 0.4844 - accuracy: 0.9217 - auc: 0.9721 - val_loss: 0.4066 - val_accuracy: 0.9541 - val_auc: 0.9922 - lr: 9.2217e-04
Epoch 11/300
31/31 [==============================] - ETA: 0s - loss: 0.4470 - accuracy: 0.9451 - auc: 0.9838
Epoch 11: accuracy improved from 0.9541 to 0.9633, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.4470 - accuracy: 0.9451 - auc: 0.9838 - val_loss: 0.3854 - val_accuracy: 0.9633 - val_auc: 0.9956 - lr: 9.0452e-04
Epoch 12/300
31/31 [==============================] - 1s 43ms/step - loss: 0.4199 - accuracy: 0.9573 - auc: 0.9887 - val_loss: 0.4132 - val_accuracy: 0.9358 - val_auc: 0.9899 - lr: 8.8527e-04
Epoch 13/300
31/31 [==============================] - 1s 44ms/step - loss: 0.4352 - accuracy: 0.9430 - auc: 0.9838 - val_loss: 0.3907 - val_accuracy: 0.9541 - val_auc: 0.9968 - lr: 8.6450e-04
Epoch 14/300
31/31 [==============================] - ETA: 0s - loss: 0.4076 - accuracy: 0.9624 - auc: 0.9921
Epoch 14: accuracy improved from 0.9633 to 0.9725, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.4076 - accuracy: 0.9624 - auc: 0.9921 - val_loss: 0.3831 - val_accuracy: 0.9725 - val_auc: 0.9959 - lr: 8.4229e-04
Epoch 15/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3953 - accuracy: 0.9664 - auc: 0.9929 - val_loss: 0.3907 - val_accuracy: 0.9541 - val_auc: 0.9932 - lr: 8.1873e-04
Epoch 16/300
31/31 [==============================] - 1s 45ms/step - loss: 0.4187 - accuracy: 0.9512 - auc: 0.9850 - val_loss: 0.3648 - val_accuracy: 0.9633 - val_auc: 0.9983 - lr: 7.9391e-04
Epoch 17/300
30/31 [============================>.] - ETA: 0s - loss: 0.3865 - accuracy: 0.9719 - auc: 0.9929
Epoch 17: AUC improved from 0.9959 to 0.9983 at same accuracy 0.9725, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.3880 - accuracy: 0.9705 - auc: 0.9923 - val_loss: 0.3636 - val_accuracy: 0.9725 - val_auc: 0.9983 - lr: 7.6794e-04
Epoch 18/300
31/31 [==============================] - ETA: 0s - loss: 0.3889 - accuracy: 0.9756 - auc: 0.9906
Epoch 18: AUC improved from 0.9983 to 0.9993 at same accuracy 0.9725, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 2s 52ms/step - loss: 0.3889 - accuracy: 0.9756 - auc: 0.9906 - val_loss: 0.3517 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 7.4090e-04
Epoch 19/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3628 - accuracy: 0.9817 - auc: 0.9974 - val_loss: 0.3557 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 7.1292e-04
Epoch 20/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3716 - accuracy: 0.9746 - auc: 0.9945 - val_loss: 0.3688 - val_accuracy: 0.9633 - val_auc: 0.9970 - lr: 6.8409e-04
Epoch 21/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3884 - accuracy: 0.9674 - auc: 0.9918 - val_loss: 0.3758 - val_accuracy: 0.9725 - val_auc: 0.9961 - lr: 6.5454e-04
Epoch 22/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3849 - accuracy: 0.9685 - auc: 0.9897 - val_loss: 0.3576 - val_accuracy: 0.9725 - val_auc: 0.9986 - lr: 6.2438e-04
Epoch 23/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3650 - accuracy: 0.9776 - auc: 0.9962 - val_loss: 0.3574 - val_accuracy: 0.9725 - val_auc: 0.9983 - lr: 5.9373e-04
Epoch 24/300
31/31 [==============================] - ETA: 0s - loss: 0.3692 - accuracy: 0.9736 - auc: 0.9936
Epoch 24: accuracy improved from 0.9725 to 0.9817, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.3692 - accuracy: 0.9736 - auc: 0.9936 - val_loss: 0.3328 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 5.6271e-04
Epoch 25/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3716 - accuracy: 0.9756 - auc: 0.9929 - val_loss: 0.3370 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 5.3144e-04
Epoch 26/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3575 - accuracy: 0.9756 - auc: 0.9972 - val_loss: 0.3414 - val_accuracy: 0.9817 - val_auc: 0.9985 - lr: 5.0005e-04
Epoch 27/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3633 - accuracy: 0.9746 - auc: 0.9956 - val_loss: 0.3391 - val_accuracy: 0.9817 - val_auc: 0.9986 - lr: 4.6866e-04
Epoch 28/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3487 - accuracy: 0.9858 - auc: 0.9982 - val_loss: 0.3303 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 4.3739e-04
Epoch 29/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3535 - accuracy: 0.9817 - auc: 0.9974 - val_loss: 0.3560 - val_accuracy: 0.9725 - val_auc: 0.9986 - lr: 4.0637e-04
Epoch 30/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3508 - accuracy: 0.9807 - auc: 0.9964 - val_loss: 0.3327 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 3.7572e-04
Epoch 31/300
31/31 [==============================] - ETA: 0s - loss: 0.3536 - accuracy: 0.9827 - auc: 0.9956
Epoch 31: accuracy improved from 0.9817 to 0.9908, saving model to models/ALL_fold7_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.3536 - accuracy: 0.9827 - auc: 0.9956 - val_loss: 0.3110 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 3.4556e-04
Epoch 32/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3393 - accuracy: 0.9888 - auc: 0.9993 - val_loss: 0.3483 - val_accuracy: 0.9725 - val_auc: 0.9990 - lr: 3.1601e-04
Epoch 33/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3541 - accuracy: 0.9807 - auc: 0.9958 - val_loss: 0.3479 - val_accuracy: 0.9725 - val_auc: 0.9992 - lr: 2.8718e-04
Epoch 34/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3395 - accuracy: 0.9868 - auc: 0.9974 - val_loss: 0.3417 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 2.5920e-04
Epoch 35/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3386 - accuracy: 0.9878 - auc: 0.9981 - val_loss: 0.3126 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 2.3216e-04
Epoch 36/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3477 - accuracy: 0.9868 - auc: 0.9961 - val_loss: 0.3372 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 2.0619e-04
Epoch 37/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3384 - accuracy: 0.9868 - auc: 0.9984 - val_loss: 0.3281 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 1.8137e-04
Epoch 38/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3293 - accuracy: 0.9898 - auc: 0.9992 - val_loss: 0.3251 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 1.5781e-04
Epoch 39/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3355 - accuracy: 0.9888 - auc: 0.9991 - val_loss: 0.3249 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 1.3560e-04
Epoch 40/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3310 - accuracy: 0.9898 - auc: 0.9997 - val_loss: 0.3280 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 1.1483e-04
Epoch 41/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3392 - accuracy: 0.9827 - auc: 0.9988 - val_loss: 0.3266 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 9.5582e-05
Epoch 42/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3314 - accuracy: 0.9888 - auc: 0.9984 - val_loss: 0.3231 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 7.7928e-05
Epoch 43/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3358 - accuracy: 0.9878 - auc: 0.9984 - val_loss: 0.3199 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 6.1940e-05
Epoch 44/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3371 - accuracy: 0.9888 - auc: 0.9971 - val_loss: 0.3148 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 4.7682e-05
Epoch 45/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3403 - accuracy: 0.9858 - auc: 0.9983 - val_loss: 0.3153 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 3.5208e-05
Epoch 46/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3430 - accuracy: 0.9847 - auc: 0.9969 - val_loss: 0.3161 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 2.4569e-05
Epoch 47/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3431 - accuracy: 0.9817 - auc: 0.9963 - val_loss: 0.3181 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 1.5807e-05
Epoch 48/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3467 - accuracy: 0.9817 - auc: 0.9956 - val_loss: 0.3182 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 8.9555e-06
Epoch 49/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3339 - accuracy: 0.9888 - auc: 0.9975 - val_loss: 0.3176 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 4.0423e-06
Epoch 50/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3395 - accuracy: 0.9827 - auc: 0.9978 - val_loss: 0.3178 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 1.0865e-06
Epoch 51/300
31/31 [==============================] - ETA: 0s - loss: 0.3316 - accuracy: 0.9868 - auc: 0.9995
Epoch 51: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
31/31 [==============================] - 1s 43ms/step - loss: 0.3316 - accuracy: 0.9868 - auc: 0.9995 - val_loss: 0.3609 - val_accuracy: 0.9725 - val_auc: 0.9965 - lr: 0.0010
Epoch 52/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3725 - accuracy: 0.9674 - auc: 0.9925 - val_loss: 0.3209 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 9.9901e-04
Epoch 53/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3512 - accuracy: 0.9807 - auc: 0.9952 - val_loss: 0.3461 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 9.9606e-04
Epoch 54/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3529 - accuracy: 0.9746 - auc: 0.9963 - val_loss: 0.3416 - val_accuracy: 0.9633 - val_auc: 1.0000 - lr: 9.9114e-04
Epoch 55/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3496 - accuracy: 0.9786 - auc: 0.9957 - val_loss: 0.3383 - val_accuracy: 0.9725 - val_auc: 0.9983 - lr: 9.8429e-04
Epoch 56/300
31/31 [==============================] - 1s 43ms/step - loss: 0.4004 - accuracy: 0.9573 - auc: 0.9832 - val_loss: 0.3588 - val_accuracy: 0.9725 - val_auc: 0.9976 - lr: 9.7553e-04
Epoch 57/300
31/31 [==============================] - 1s 44ms/step - loss: 0.4057 - accuracy: 0.9542 - auc: 0.9831 - val_loss: 0.3615 - val_accuracy: 0.9725 - val_auc: 0.9986 - lr: 9.6489e-04
Epoch 58/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3356 - accuracy: 0.9847 - auc: 0.9974 - val_loss: 0.3242 - val_accuracy: 0.9725 - val_auc: 0.9986 - lr: 9.5242e-04
Epoch 59/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3393 - accuracy: 0.9827 - auc: 0.9975 - val_loss: 0.3147 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 9.3816e-04
Epoch 60/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3302 - accuracy: 0.9847 - auc: 0.9980 - val_loss: 0.3387 - val_accuracy: 0.9817 - val_auc: 0.9983 - lr: 9.2217e-04
Epoch 61/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3181 - accuracy: 0.9919 - auc: 0.9985 - val_loss: 0.3075 - val_accuracy: 0.9908 - val_auc: 0.9990 - lr: 9.0452e-04
Epoch 62/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3358 - accuracy: 0.9807 - auc: 0.9971 - val_loss: 0.3159 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 8.8527e-04
Epoch 63/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3285 - accuracy: 0.9858 - auc: 0.9968 - val_loss: 0.3066 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 8.6450e-04
Epoch 64/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3148 - accuracy: 0.9929 - auc: 0.9991 - val_loss: 0.3204 - val_accuracy: 0.9817 - val_auc: 0.9992 - lr: 8.4229e-04
Epoch 65/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3267 - accuracy: 0.9878 - auc: 0.9956 - val_loss: 0.3203 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 8.1873e-04
Epoch 66/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3097 - accuracy: 0.9939 - auc: 0.9987 - val_loss: 0.3349 - val_accuracy: 0.9725 - val_auc: 0.9992 - lr: 7.9391e-04
Epoch 67/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3062 - accuracy: 0.9919 - auc: 0.9996 - val_loss: 0.3198 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 7.6794e-04
Epoch 68/300
30/31 [============================>.] - ETA: 0s - loss: 0.3198 - accuracy: 0.9812 - auc: 0.9976
Epoch 68: accuracy improved from 0.9908 to 1.0000, saving model to models/ALL_fold7_best.h5

*** ACHIEVED 100% VALIDATION ACCURACY AT EPOCH 68 WITH AUC 1.0000! ***

31/31 [==============================] - 1s 48ms/step - loss: 0.3194 - accuracy: 0.9817 - auc: 0.9977 - val_loss: 0.2788 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 7.4090e-04
Epoch 69/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3295 - accuracy: 0.9837 - auc: 0.9934 - val_loss: 0.2799 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 7.1292e-04
Epoch 70/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3217 - accuracy: 0.9847 - auc: 0.9953 - val_loss: 0.3137 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 6.8409e-04
Epoch 71/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3478 - accuracy: 0.9725 - auc: 0.9934 - val_loss: 0.3338 - val_accuracy: 0.9725 - val_auc: 0.9983 - lr: 6.5454e-04
Epoch 72/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3000 - accuracy: 0.9969 - auc: 0.9990 - val_loss: 0.3139 - val_accuracy: 0.9725 - val_auc: 0.9990 - lr: 6.2438e-04
Epoch 73/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2980 - accuracy: 0.9959 - auc: 0.9997 - val_loss: 0.2992 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 5.9373e-04
Epoch 74/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3148 - accuracy: 0.9898 - auc: 0.9965 - val_loss: 0.3168 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 5.6271e-04
Epoch 75/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3117 - accuracy: 0.9858 - auc: 0.9982 - val_loss: 0.3157 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 5.3144e-04
Epoch 76/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2990 - accuracy: 0.9949 - auc: 0.9995 - val_loss: 0.3005 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 5.0005e-04
Epoch 77/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2919 - accuracy: 0.9939 - auc: 0.9999 - val_loss: 0.3016 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 4.6866e-04
Epoch 78/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2947 - accuracy: 0.9939 - auc: 0.9997 - val_loss: 0.3147 - val_accuracy: 0.9817 - val_auc: 0.9985 - lr: 4.3739e-04
Epoch 79/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2938 - accuracy: 0.9939 - auc: 0.9996 - val_loss: 0.3225 - val_accuracy: 0.9817 - val_auc: 0.9978 - lr: 4.0637e-04
Epoch 80/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2919 - accuracy: 0.9929 - auc: 0.9999 - val_loss: 0.3029 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 3.7572e-04
Epoch 81/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2876 - accuracy: 0.9959 - auc: 0.9986 - val_loss: 0.3011 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 3.4556e-04
Epoch 82/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2977 - accuracy: 0.9939 - auc: 0.9984 - val_loss: 0.2917 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 3.1601e-04
Epoch 83/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2883 - accuracy: 0.9939 - auc: 0.9999 - val_loss: 0.2976 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 2.8718e-04
Epoch 84/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2894 - accuracy: 0.9969 - auc: 0.9995 - val_loss: 0.2952 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 2.5920e-04
Epoch 85/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2833 - accuracy: 0.9959 - auc: 1.0000 - val_loss: 0.2810 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 2.3216e-04
Epoch 86/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2843 - accuracy: 0.9959 - auc: 1.0000 - val_loss: 0.3034 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 2.0619e-04
Epoch 87/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2830 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.3073 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 1.8137e-04
Epoch 88/300
31/31 [==============================] - ETA: 0s - loss: 0.2836 - accuracy: 0.9969 - auc: 0.9999
Epoch 88: ReduceLROnPlateau reducing learning rate to 7.890533743193373e-05.
31/31 [==============================] - 1s 41ms/step - loss: 0.2836 - accuracy: 0.9969 - auc: 0.9999 - val_loss: 0.3109 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 1.5781e-04
Epoch 89/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2874 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.3155 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 1.3560e-04
Epoch 90/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2884 - accuracy: 0.9939 - auc: 0.9995 - val_loss: 0.3092 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 1.1483e-04
Epoch 91/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2946 - accuracy: 0.9919 - auc: 0.9991 - val_loss: 0.3087 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 9.5582e-05
Epoch 92/300
31/31 [==============================] - 1s 41ms/step - loss: 0.2917 - accuracy: 0.9929 - auc: 0.9986 - val_loss: 0.3104 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 7.7928e-05
Epoch 93/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2900 - accuracy: 0.9959 - auc: 0.9983 - val_loss: 0.3081 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 6.1940e-05
Epoch 94/300
31/31 [==============================] - 1s 41ms/step - loss: 0.2878 - accuracy: 0.9929 - auc: 0.9999 - val_loss: 0.3026 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 4.7682e-05
Epoch 95/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2905 - accuracy: 0.9949 - auc: 0.9998 - val_loss: 0.2969 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 3.5208e-05
Epoch 96/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2801 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2931 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 2.4569e-05
Epoch 97/300
31/31 [==============================] - 1s 41ms/step - loss: 0.2822 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.2920 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 1.5807e-05
Epoch 98/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2841 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.2926 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 8.9555e-06
Epoch 99/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2867 - accuracy: 0.9939 - auc: 0.9992 - val_loss: 0.2929 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 4.0423e-06
Epoch 100/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2825 - accuracy: 0.9959 - auc: 1.0000 - val_loss: 0.2928 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 1.0865e-06
Epoch 101/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2874 - accuracy: 0.9959 - auc: 0.9999 - val_loss: 0.2646 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 0.0010
Epoch 102/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2832 - accuracy: 0.9949 - auc: 0.9999 - val_loss: 0.2728 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 9.9901e-04
Epoch 103/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3029 - accuracy: 0.9837 - auc: 0.9972 - val_loss: 0.2652 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 9.9606e-04
Epoch 104/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3168 - accuracy: 0.9797 - auc: 0.9927 - val_loss: 0.3189 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 9.9114e-04
Epoch 105/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2995 - accuracy: 0.9837 - auc: 0.9980 - val_loss: 0.2645 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 9.8429e-04
Epoch 106/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2878 - accuracy: 0.9898 - auc: 0.9976 - val_loss: 0.2598 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 9.7553e-04
Epoch 107/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3034 - accuracy: 0.9847 - auc: 0.9966 - val_loss: 0.2559 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 9.6489e-04
Epoch 108/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3032 - accuracy: 0.9837 - auc: 0.9946 - val_loss: 0.3087 - val_accuracy: 0.9817 - val_auc: 0.9986 - lr: 9.5242e-04
Epoch 109/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2961 - accuracy: 0.9878 - auc: 0.9962 - val_loss: 0.3047 - val_accuracy: 0.9633 - val_auc: 0.9990 - lr: 9.3816e-04
Epoch 110/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2822 - accuracy: 0.9929 - auc: 0.9982 - val_loss: 0.3144 - val_accuracy: 0.9725 - val_auc: 0.9976 - lr: 9.2217e-04
Epoch 111/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2775 - accuracy: 0.9929 - auc: 0.9991 - val_loss: 0.2513 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 9.0452e-04
Epoch 112/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2768 - accuracy: 0.9939 - auc: 0.9993 - val_loss: 0.2961 - val_accuracy: 0.9817 - val_auc: 0.9992 - lr: 8.8527e-04
Epoch 113/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2823 - accuracy: 0.9908 - auc: 0.9966 - val_loss: 0.2738 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 8.6450e-04
Epoch 114/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2919 - accuracy: 0.9858 - auc: 0.9961 - val_loss: 0.2536 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 8.4229e-04
Epoch 115/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2958 - accuracy: 0.9817 - auc: 0.9968 - val_loss: 0.2764 - val_accuracy: 0.9817 - val_auc: 0.9990 - lr: 8.1873e-04
Epoch 116/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2903 - accuracy: 0.9827 - auc: 0.9970 - val_loss: 0.2463 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 7.9391e-04
Epoch 117/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2646 - accuracy: 0.9959 - auc: 0.9999 - val_loss: 0.2452 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 7.6794e-04
Epoch 118/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2938 - accuracy: 0.9858 - auc: 0.9938 - val_loss: 0.2825 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 7.4090e-04
Epoch 119/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2752 - accuracy: 0.9929 - auc: 0.9983 - val_loss: 0.2795 - val_accuracy: 0.9817 - val_auc: 0.9985 - lr: 7.1292e-04
Epoch 120/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2684 - accuracy: 0.9949 - auc: 0.9993 - val_loss: 0.2458 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 6.8409e-04
Epoch 121/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2685 - accuracy: 0.9949 - auc: 0.9977 - val_loss: 0.2609 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 6.5454e-04
Epoch 122/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2527 - accuracy: 1.0000 - auc: 1.0000 - val_loss: 0.2587 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 6.2438e-04
Epoch 123/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2574 - accuracy: 0.9969 - auc: 0.9998 - val_loss: 0.2412 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 5.9373e-04
Epoch 124/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2528 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2423 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 5.6271e-04
Epoch 125/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2513 - accuracy: 0.9980 - auc: 0.9999 - val_loss: 0.2564 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 5.3144e-04
Epoch 126/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2548 - accuracy: 0.9949 - auc: 0.9998 - val_loss: 0.2625 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 5.0005e-04
Epoch 127/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2625 - accuracy: 0.9929 - auc: 0.9987 - val_loss: 0.2392 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 4.6866e-04
Epoch 128/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2507 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2388 - val_accuracy: 1.0000 - val_auc: 1.0000 - lr: 4.3739e-04
Epoch 128: early stopping

Restoring best model from epoch 68 with accuracy 1.0000 and AUC 1.0000

--- Fold 7 Results (threshold=0.5) ---
**ACCURACY: 1.0000**
AUC: 1.0000
Sensitivity (Recall): 1.0000
Precision: 1.0000
F1-Score: 1.0000
Specificity: 1.0000

*** ACHIEVED 100% ACCURACY ON FOLD 7! ***

============================================================
FOLD 8/10
============================================================

Training fold 8 (selecting best model by accuracy, then AUC)...
Epoch 1/300
30/31 [============================>.] - ETA: 0s - loss: 0.9318 - accuracy: 0.5365 - auc: 0.5580
Epoch 1: accuracy improved from -inf to 0.5872, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 9s 76ms/step - loss: 0.9285 - accuracy: 0.5402 - auc: 0.5627 - val_loss: 0.8282 - val_accuracy: 0.5872 - val_auc: 0.7097 - lr: 0.0010
Epoch 2/300
30/31 [============================>.] - ETA: 0s - loss: 0.8300 - accuracy: 0.6000 - auc: 0.6688
Epoch 2: accuracy improved from 0.5872 to 0.6697, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.8311 - accuracy: 0.5972 - auc: 0.6670 - val_loss: 0.8084 - val_accuracy: 0.6697 - val_auc: 0.7180 - lr: 9.9901e-04
Epoch 3/300
31/31 [==============================] - 1s 42ms/step - loss: 0.7904 - accuracy: 0.6531 - auc: 0.7284 - val_loss: 0.7917 - val_accuracy: 0.6606 - val_auc: 0.7753 - lr: 9.9606e-04
Epoch 4/300
31/31 [==============================] - ETA: 0s - loss: 0.7598 - accuracy: 0.6857 - auc: 0.7627
Epoch 4: accuracy improved from 0.6697 to 0.6789, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 1s 46ms/step - loss: 0.7598 - accuracy: 0.6857 - auc: 0.7627 - val_loss: 0.7686 - val_accuracy: 0.6789 - val_auc: 0.8180 - lr: 9.9114e-04
Epoch 5/300
30/31 [============================>.] - ETA: 0s - loss: 0.7110 - accuracy: 0.7365 - auc: 0.8259
Epoch 5: accuracy improved from 0.6789 to 0.6972, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.7100 - accuracy: 0.7365 - auc: 0.8265 - val_loss: 0.7481 - val_accuracy: 0.6972 - val_auc: 0.8631 - lr: 9.8429e-04
Epoch 6/300
31/31 [==============================] - ETA: 0s - loss: 0.6811 - accuracy: 0.7792 - auc: 0.8652
Epoch 6: accuracy improved from 0.6972 to 0.7798, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 2s 60ms/step - loss: 0.6811 - accuracy: 0.7792 - auc: 0.8652 - val_loss: 0.7175 - val_accuracy: 0.7798 - val_auc: 0.9164 - lr: 9.7553e-04
Epoch 7/300
31/31 [==============================] - ETA: 0s - loss: 0.6397 - accuracy: 0.8108 - auc: 0.8911
Epoch 7: accuracy improved from 0.7798 to 0.8349, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.6397 - accuracy: 0.8108 - auc: 0.8911 - val_loss: 0.6590 - val_accuracy: 0.8349 - val_auc: 0.9515 - lr: 9.6489e-04
Epoch 8/300
31/31 [==============================] - ETA: 0s - loss: 0.5991 - accuracy: 0.8433 - auc: 0.9201
Epoch 8: accuracy improved from 0.8349 to 0.8716, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.5991 - accuracy: 0.8433 - auc: 0.9201 - val_loss: 0.5753 - val_accuracy: 0.8716 - val_auc: 0.9758 - lr: 9.5242e-04
Epoch 9/300
31/31 [==============================] - ETA: 0s - loss: 0.5273 - accuracy: 0.8973 - auc: 0.9627
Epoch 9: AUC improved from 0.9758 to 0.9846 at same accuracy 0.8716, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.5273 - accuracy: 0.8973 - auc: 0.9627 - val_loss: 0.5313 - val_accuracy: 0.8716 - val_auc: 0.9846 - lr: 9.3816e-04
Epoch 10/300
30/31 [============================>.] - ETA: 0s - loss: 0.5165 - accuracy: 0.9115 - auc: 0.9601
Epoch 10: accuracy improved from 0.8716 to 0.9358, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 2s 48ms/step - loss: 0.5180 - accuracy: 0.9105 - auc: 0.9590 - val_loss: 0.4791 - val_accuracy: 0.9358 - val_auc: 0.9876 - lr: 9.2217e-04
Epoch 11/300
31/31 [==============================] - 1s 43ms/step - loss: 0.5061 - accuracy: 0.9156 - auc: 0.9634 - val_loss: 0.4452 - val_accuracy: 0.9358 - val_auc: 0.9853 - lr: 9.0452e-04
Epoch 12/300
31/31 [==============================] - 1s 42ms/step - loss: 0.4576 - accuracy: 0.9318 - auc: 0.9802 - val_loss: 0.4207 - val_accuracy: 0.9358 - val_auc: 0.9873 - lr: 8.8527e-04
Epoch 13/300
30/31 [============================>.] - ETA: 0s - loss: 0.4612 - accuracy: 0.9354 - auc: 0.9770
Epoch 13: accuracy improved from 0.9358 to 0.9450, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.4662 - accuracy: 0.9329 - auc: 0.9744 - val_loss: 0.3977 - val_accuracy: 0.9450 - val_auc: 0.9932 - lr: 8.6450e-04
Epoch 14/300
31/31 [==============================] - ETA: 0s - loss: 0.4268 - accuracy: 0.9471 - auc: 0.9868
Epoch 14: accuracy improved from 0.9450 to 0.9633, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.4268 - accuracy: 0.9471 - auc: 0.9868 - val_loss: 0.3846 - val_accuracy: 0.9633 - val_auc: 0.9954 - lr: 8.4229e-04
Epoch 15/300
31/31 [==============================] - 1s 43ms/step - loss: 0.4060 - accuracy: 0.9593 - auc: 0.9920 - val_loss: 0.3829 - val_accuracy: 0.9541 - val_auc: 0.9956 - lr: 8.1873e-04
Epoch 16/300
31/31 [==============================] - 1s 44ms/step - loss: 0.4105 - accuracy: 0.9552 - auc: 0.9879 - val_loss: 0.3897 - val_accuracy: 0.9450 - val_auc: 0.9944 - lr: 7.9391e-04
Epoch 17/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3818 - accuracy: 0.9685 - auc: 0.9969 - val_loss: 0.4055 - val_accuracy: 0.9266 - val_auc: 0.9919 - lr: 7.6794e-04
Epoch 18/300
30/31 [============================>.] - ETA: 0s - loss: 0.3844 - accuracy: 0.9719 - auc: 0.9930
Epoch 18: AUC improved from 0.9954 to 0.9980 at same accuracy 0.9633, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.3844 - accuracy: 0.9715 - auc: 0.9931 - val_loss: 0.3582 - val_accuracy: 0.9633 - val_auc: 0.9980 - lr: 7.4090e-04
Epoch 19/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3853 - accuracy: 0.9746 - auc: 0.9904 - val_loss: 0.3747 - val_accuracy: 0.9541 - val_auc: 0.9969 - lr: 7.1292e-04
Epoch 20/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3875 - accuracy: 0.9664 - auc: 0.9919 - val_loss: 0.3896 - val_accuracy: 0.9633 - val_auc: 0.9936 - lr: 6.8409e-04
Epoch 21/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3723 - accuracy: 0.9736 - auc: 0.9941 - val_loss: 0.4087 - val_accuracy: 0.9266 - val_auc: 0.9936 - lr: 6.5454e-04
Epoch 22/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3735 - accuracy: 0.9654 - auc: 0.9953 - val_loss: 0.3734 - val_accuracy: 0.9633 - val_auc: 0.9961 - lr: 6.2438e-04
Epoch 23/300
30/31 [============================>.] - ETA: 0s - loss: 0.4077 - accuracy: 0.9552 - auc: 0.9862
Epoch 23: accuracy improved from 0.9633 to 0.9908, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.4057 - accuracy: 0.9563 - auc: 0.9866 - val_loss: 0.3469 - val_accuracy: 0.9908 - val_auc: 0.9968 - lr: 5.9373e-04
Epoch 24/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3649 - accuracy: 0.9766 - auc: 0.9960 - val_loss: 0.3719 - val_accuracy: 0.9725 - val_auc: 0.9934 - lr: 5.6271e-04
Epoch 25/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3696 - accuracy: 0.9715 - auc: 0.9954 - val_loss: 0.3946 - val_accuracy: 0.9633 - val_auc: 0.9915 - lr: 5.3144e-04
Epoch 26/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3521 - accuracy: 0.9807 - auc: 0.9981 - val_loss: 0.3533 - val_accuracy: 0.9725 - val_auc: 0.9963 - lr: 5.0005e-04
Epoch 27/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3558 - accuracy: 0.9817 - auc: 0.9966 - val_loss: 0.3838 - val_accuracy: 0.9450 - val_auc: 0.9941 - lr: 4.6866e-04
Epoch 28/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3557 - accuracy: 0.9797 - auc: 0.9974 - val_loss: 0.3795 - val_accuracy: 0.9450 - val_auc: 0.9947 - lr: 4.3739e-04
Epoch 29/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3460 - accuracy: 0.9847 - auc: 0.9977 - val_loss: 0.4084 - val_accuracy: 0.9358 - val_auc: 0.9920 - lr: 4.0637e-04
Epoch 30/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3483 - accuracy: 0.9837 - auc: 0.9978 - val_loss: 0.3948 - val_accuracy: 0.9358 - val_auc: 0.9925 - lr: 3.7572e-04
Epoch 31/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3474 - accuracy: 0.9898 - auc: 0.9978 - val_loss: 0.4066 - val_accuracy: 0.9358 - val_auc: 0.9920 - lr: 3.4556e-04
Epoch 32/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3431 - accuracy: 0.9878 - auc: 0.9971 - val_loss: 0.3864 - val_accuracy: 0.9541 - val_auc: 0.9942 - lr: 3.1601e-04
Epoch 33/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3506 - accuracy: 0.9797 - auc: 0.9977 - val_loss: 0.3714 - val_accuracy: 0.9633 - val_auc: 0.9958 - lr: 2.8718e-04
Epoch 34/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3507 - accuracy: 0.9837 - auc: 0.9954 - val_loss: 0.3675 - val_accuracy: 0.9633 - val_auc: 0.9956 - lr: 2.5920e-04
Epoch 35/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3326 - accuracy: 0.9908 - auc: 0.9995 - val_loss: 0.3656 - val_accuracy: 0.9633 - val_auc: 0.9959 - lr: 2.3216e-04
Epoch 36/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3349 - accuracy: 0.9868 - auc: 0.9990 - val_loss: 0.3678 - val_accuracy: 0.9541 - val_auc: 0.9963 - lr: 2.0619e-04
Epoch 37/300
31/31 [==============================] - 1s 41ms/step - loss: 0.3425 - accuracy: 0.9878 - auc: 0.9978 - val_loss: 0.3492 - val_accuracy: 0.9725 - val_auc: 0.9973 - lr: 1.8137e-04
Epoch 38/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3453 - accuracy: 0.9817 - auc: 0.9986 - val_loss: 0.3605 - val_accuracy: 0.9541 - val_auc: 0.9956 - lr: 1.5781e-04
Epoch 39/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3336 - accuracy: 0.9888 - auc: 0.9990 - val_loss: 0.3579 - val_accuracy: 0.9633 - val_auc: 0.9966 - lr: 1.3560e-04
Epoch 40/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3331 - accuracy: 0.9898 - auc: 0.9996 - val_loss: 0.3537 - val_accuracy: 0.9725 - val_auc: 0.9969 - lr: 1.1483e-04
Epoch 41/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3423 - accuracy: 0.9868 - auc: 0.9982 - val_loss: 0.3522 - val_accuracy: 0.9725 - val_auc: 0.9969 - lr: 9.5582e-05
Epoch 42/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3338 - accuracy: 0.9878 - auc: 0.9981 - val_loss: 0.3518 - val_accuracy: 0.9725 - val_auc: 0.9968 - lr: 7.7928e-05
Epoch 43/300
31/31 [==============================] - ETA: 0s - loss: 0.3540 - accuracy: 0.9837 - auc: 0.9953
Epoch 43: ReduceLROnPlateau reducing learning rate to 3.0970237276051193e-05.
31/31 [==============================] - 1s 43ms/step - loss: 0.3540 - accuracy: 0.9837 - auc: 0.9953 - val_loss: 0.3551 - val_accuracy: 0.9633 - val_auc: 0.9969 - lr: 6.1940e-05
Epoch 44/300
31/31 [==============================] - 1s 41ms/step - loss: 0.3357 - accuracy: 0.9888 - auc: 0.9990 - val_loss: 0.3598 - val_accuracy: 0.9633 - val_auc: 0.9966 - lr: 4.7682e-05
Epoch 45/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3306 - accuracy: 0.9908 - auc: 0.9992 - val_loss: 0.3622 - val_accuracy: 0.9633 - val_auc: 0.9966 - lr: 3.5208e-05
Epoch 46/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3244 - accuracy: 0.9949 - auc: 0.9989 - val_loss: 0.3644 - val_accuracy: 0.9541 - val_auc: 0.9966 - lr: 2.4569e-05
Epoch 47/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3502 - accuracy: 0.9827 - auc: 0.9958 - val_loss: 0.3620 - val_accuracy: 0.9541 - val_auc: 0.9966 - lr: 1.5807e-05
Epoch 48/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3432 - accuracy: 0.9858 - auc: 0.9965 - val_loss: 0.3620 - val_accuracy: 0.9633 - val_auc: 0.9966 - lr: 8.9555e-06
Epoch 49/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3334 - accuracy: 0.9847 - auc: 0.9983 - val_loss: 0.3629 - val_accuracy: 0.9633 - val_auc: 0.9966 - lr: 4.0423e-06
Epoch 50/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3282 - accuracy: 0.9939 - auc: 0.9984 - val_loss: 0.3630 - val_accuracy: 0.9633 - val_auc: 0.9966 - lr: 1.0865e-06
Epoch 51/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3436 - accuracy: 0.9858 - auc: 0.9973 - val_loss: 0.3573 - val_accuracy: 0.9725 - val_auc: 0.9980 - lr: 0.0010
Epoch 52/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3979 - accuracy: 0.9502 - auc: 0.9887 - val_loss: 0.4308 - val_accuracy: 0.9541 - val_auc: 0.9903 - lr: 9.9901e-04
Epoch 53/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3829 - accuracy: 0.9644 - auc: 0.9906 - val_loss: 0.3984 - val_accuracy: 0.9633 - val_auc: 0.9907 - lr: 9.9606e-04
Epoch 54/300
31/31 [==============================] - 2s 49ms/step - loss: 0.3543 - accuracy: 0.9746 - auc: 0.9957 - val_loss: 0.3568 - val_accuracy: 0.9725 - val_auc: 0.9959 - lr: 9.9114e-04
Epoch 55/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3357 - accuracy: 0.9847 - auc: 0.9981 - val_loss: 0.4136 - val_accuracy: 0.9266 - val_auc: 0.9890 - lr: 9.8429e-04
Epoch 56/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3535 - accuracy: 0.9786 - auc: 0.9939 - val_loss: 0.3543 - val_accuracy: 0.9725 - val_auc: 0.9981 - lr: 9.7553e-04
Epoch 57/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3588 - accuracy: 0.9736 - auc: 0.9929 - val_loss: 0.4477 - val_accuracy: 0.9450 - val_auc: 0.9839 - lr: 9.6489e-04
Epoch 58/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3535 - accuracy: 0.9766 - auc: 0.9940 - val_loss: 0.3797 - val_accuracy: 0.9541 - val_auc: 0.9956 - lr: 9.5242e-04
Epoch 59/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3236 - accuracy: 0.9888 - auc: 0.9985 - val_loss: 0.3369 - val_accuracy: 0.9817 - val_auc: 0.9983 - lr: 9.3816e-04
Epoch 60/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3279 - accuracy: 0.9858 - auc: 0.9984 - val_loss: 0.3410 - val_accuracy: 0.9725 - val_auc: 0.9976 - lr: 9.2217e-04
Epoch 61/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3345 - accuracy: 0.9837 - auc: 0.9957 - val_loss: 0.3399 - val_accuracy: 0.9725 - val_auc: 0.9976 - lr: 9.0452e-04
Epoch 62/300
31/31 [==============================] - ETA: 0s - loss: 0.3212 - accuracy: 0.9898 - auc: 0.9968
Epoch 62: AUC improved from 0.9968 to 0.9997 at same accuracy 0.9908, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.3212 - accuracy: 0.9898 - auc: 0.9968 - val_loss: 0.3053 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 8.8527e-04
Epoch 63/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3253 - accuracy: 0.9878 - auc: 0.9978 - val_loss: 0.3267 - val_accuracy: 0.9817 - val_auc: 0.9983 - lr: 8.6450e-04
Epoch 64/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3108 - accuracy: 0.9919 - auc: 0.9993 - val_loss: 0.3103 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 8.4229e-04
Epoch 65/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3366 - accuracy: 0.9797 - auc: 0.9951 - val_loss: 0.3190 - val_accuracy: 0.9817 - val_auc: 0.9983 - lr: 8.1873e-04
Epoch 66/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3350 - accuracy: 0.9766 - auc: 0.9962 - val_loss: 0.4243 - val_accuracy: 0.9174 - val_auc: 0.9905 - lr: 7.9391e-04
Epoch 67/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3282 - accuracy: 0.9817 - auc: 0.9972 - val_loss: 0.3574 - val_accuracy: 0.9633 - val_auc: 0.9966 - lr: 7.6794e-04
Epoch 68/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3208 - accuracy: 0.9868 - auc: 0.9978 - val_loss: 0.3347 - val_accuracy: 0.9725 - val_auc: 0.9976 - lr: 7.4090e-04
Epoch 69/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3273 - accuracy: 0.9868 - auc: 0.9968 - val_loss: 0.3266 - val_accuracy: 0.9817 - val_auc: 0.9971 - lr: 7.1292e-04
Epoch 70/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3214 - accuracy: 0.9868 - auc: 0.9970 - val_loss: 0.3220 - val_accuracy: 0.9817 - val_auc: 0.9976 - lr: 6.8409e-04
Epoch 71/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3047 - accuracy: 0.9919 - auc: 0.9987 - val_loss: 0.3259 - val_accuracy: 0.9725 - val_auc: 0.9969 - lr: 6.5454e-04
Epoch 72/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3037 - accuracy: 0.9898 - auc: 0.9992 - val_loss: 0.3313 - val_accuracy: 0.9633 - val_auc: 0.9990 - lr: 6.2438e-04
Epoch 73/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3005 - accuracy: 0.9939 - auc: 0.9995 - val_loss: 0.3366 - val_accuracy: 0.9633 - val_auc: 0.9978 - lr: 5.9373e-04
Epoch 74/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3165 - accuracy: 0.9827 - auc: 0.9986 - val_loss: 0.3267 - val_accuracy: 0.9725 - val_auc: 0.9986 - lr: 5.6271e-04
Epoch 75/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3004 - accuracy: 0.9939 - auc: 0.9993 - val_loss: 0.3070 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 5.3144e-04
Epoch 76/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3047 - accuracy: 0.9888 - auc: 0.9980 - val_loss: 0.2986 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 5.0005e-04
Epoch 77/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2983 - accuracy: 0.9939 - auc: 0.9989 - val_loss: 0.3094 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 4.6866e-04
Epoch 78/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2891 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.3031 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 4.3739e-04
Epoch 79/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2876 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2987 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 4.0637e-04
Epoch 80/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3064 - accuracy: 0.9908 - auc: 0.9986 - val_loss: 0.2885 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 3.7572e-04
Epoch 81/300
30/31 [============================>.] - ETA: 0s - loss: 0.2968 - accuracy: 0.9927 - auc: 0.9990
Epoch 81: AUC improved from 0.9997 to 1.0000 at same accuracy 0.9908, saving model to models/ALL_fold8_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.2964 - accuracy: 0.9929 - auc: 0.9990 - val_loss: 0.2902 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 3.4556e-04
Epoch 82/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2957 - accuracy: 0.9959 - auc: 0.9991 - val_loss: 0.2886 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 3.1601e-04
Epoch 83/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2887 - accuracy: 0.9969 - auc: 0.9995 - val_loss: 0.2901 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 2.8718e-04
Epoch 83: early stopping

Restoring best model from epoch 81 with accuracy 0.9908 and AUC 1.0000

--- Fold 8 Results (threshold=0.5) ---
**ACCURACY: 0.9908**
AUC: 1.0000
Sensitivity (Recall): 1.0000
Precision: 0.9833
F1-Score: 0.9916
Specificity: 0.9800

============================================================
FOLD 9/10
============================================================

Training fold 9 (selecting best model by accuracy, then AUC)...
Epoch 1/300
31/31 [==============================] - ETA: 0s - loss: 0.9347 - accuracy: 0.5300 - auc: 0.5717
Epoch 1: accuracy improved from -inf to 0.7156, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 10s 80ms/step - loss: 0.9347 - accuracy: 0.5300 - auc: 0.5717 - val_loss: 0.8490 - val_accuracy: 0.7156 - val_auc: 0.7661 - lr: 0.0010
Epoch 2/300
31/31 [==============================] - ETA: 0s - loss: 0.8307 - accuracy: 0.6409 - auc: 0.6881
Epoch 2: accuracy improved from 0.7156 to 0.7615, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.8307 - accuracy: 0.6409 - auc: 0.6881 - val_loss: 0.8108 - val_accuracy: 0.7615 - val_auc: 0.8086 - lr: 9.9901e-04
Epoch 3/300
30/31 [============================>.] - ETA: 0s - loss: 0.8008 - accuracy: 0.6646 - auc: 0.7280
Epoch 3: accuracy improved from 0.7615 to 0.7706, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.7984 - accuracy: 0.6673 - auc: 0.7312 - val_loss: 0.7590 - val_accuracy: 0.7706 - val_auc: 0.8715 - lr: 9.9606e-04
Epoch 4/300
31/31 [==============================] - ETA: 0s - loss: 0.7412 - accuracy: 0.7101 - auc: 0.8017
Epoch 4: accuracy improved from 0.7706 to 0.7982, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.7412 - accuracy: 0.7101 - auc: 0.8017 - val_loss: 0.7055 - val_accuracy: 0.7982 - val_auc: 0.9192 - lr: 9.9114e-04
Epoch 5/300
31/31 [==============================] - ETA: 0s - loss: 0.6730 - accuracy: 0.7792 - auc: 0.8775
Epoch 5: accuracy improved from 0.7982 to 0.8440, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.6730 - accuracy: 0.7792 - auc: 0.8775 - val_loss: 0.6456 - val_accuracy: 0.8440 - val_auc: 0.9349 - lr: 9.8429e-04
Epoch 6/300
30/31 [============================>.] - ETA: 0s - loss: 0.6262 - accuracy: 0.8292 - auc: 0.9125
Epoch 6: AUC improved from 0.9349 to 0.9646 at same accuracy 0.8440, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.6263 - accuracy: 0.8291 - auc: 0.9118 - val_loss: 0.5973 - val_accuracy: 0.8440 - val_auc: 0.9646 - lr: 9.7553e-04
Epoch 7/300
30/31 [============================>.] - ETA: 0s - loss: 0.5736 - accuracy: 0.8677 - auc: 0.9425
Epoch 7: accuracy improved from 0.8440 to 0.8716, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 54ms/step - loss: 0.5738 - accuracy: 0.8667 - auc: 0.9420 - val_loss: 0.5472 - val_accuracy: 0.8716 - val_auc: 0.9692 - lr: 9.6489e-04
Epoch 8/300
30/31 [============================>.] - ETA: 0s - loss: 0.5393 - accuracy: 0.8823 - auc: 0.9538
Epoch 8: accuracy improved from 0.8716 to 0.8991, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.5386 - accuracy: 0.8830 - auc: 0.9543 - val_loss: 0.4953 - val_accuracy: 0.8991 - val_auc: 0.9873 - lr: 9.5242e-04
Epoch 9/300
31/31 [==============================] - 1s 45ms/step - loss: 0.5033 - accuracy: 0.9166 - auc: 0.9679 - val_loss: 0.4996 - val_accuracy: 0.8716 - val_auc: 0.9761 - lr: 9.3816e-04
Epoch 10/300
30/31 [============================>.] - ETA: 0s - loss: 0.4908 - accuracy: 0.9115 - auc: 0.9695
Epoch 10: accuracy improved from 0.8991 to 0.9266, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.4919 - accuracy: 0.9105 - auc: 0.9690 - val_loss: 0.4796 - val_accuracy: 0.9266 - val_auc: 0.9766 - lr: 9.2217e-04
Epoch 11/300
31/31 [==============================] - ETA: 0s - loss: 0.4568 - accuracy: 0.9339 - auc: 0.9818
Epoch 11: accuracy improved from 0.9266 to 0.9358, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 51ms/step - loss: 0.4568 - accuracy: 0.9339 - auc: 0.9818 - val_loss: 0.4384 - val_accuracy: 0.9358 - val_auc: 0.9869 - lr: 9.0452e-04
Epoch 12/300
30/31 [============================>.] - ETA: 0s - loss: 0.4620 - accuracy: 0.9292 - auc: 0.9763
Epoch 12: accuracy improved from 0.9358 to 0.9450, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.4611 - accuracy: 0.9308 - auc: 0.9767 - val_loss: 0.4287 - val_accuracy: 0.9450 - val_auc: 0.9858 - lr: 8.8527e-04
Epoch 13/300
31/31 [==============================] - 1s 43ms/step - loss: 0.4305 - accuracy: 0.9532 - auc: 0.9846 - val_loss: 0.4284 - val_accuracy: 0.9358 - val_auc: 0.9888 - lr: 8.6450e-04
Epoch 14/300
31/31 [==============================] - ETA: 0s - loss: 0.4181 - accuracy: 0.9563 - auc: 0.9880
Epoch 14: accuracy improved from 0.9450 to 0.9541, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.4181 - accuracy: 0.9563 - auc: 0.9880 - val_loss: 0.4144 - val_accuracy: 0.9541 - val_auc: 0.9888 - lr: 8.4229e-04
Epoch 15/300
31/31 [==============================] - 1s 43ms/step - loss: 0.4129 - accuracy: 0.9532 - auc: 0.9880 - val_loss: 0.4035 - val_accuracy: 0.9358 - val_auc: 0.9934 - lr: 8.1873e-04
Epoch 16/300
31/31 [==============================] - ETA: 0s - loss: 0.3888 - accuracy: 0.9603 - auc: 0.9951
Epoch 16: AUC improved from 0.9888 to 0.9947 at same accuracy 0.9541, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 48ms/step - loss: 0.3888 - accuracy: 0.9603 - auc: 0.9951 - val_loss: 0.4118 - val_accuracy: 0.9541 - val_auc: 0.9947 - lr: 7.9391e-04
Epoch 17/300
31/31 [==============================] - ETA: 0s - loss: 0.3854 - accuracy: 0.9736 - auc: 0.9931
Epoch 17: accuracy improved from 0.9541 to 0.9725, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.3854 - accuracy: 0.9736 - auc: 0.9931 - val_loss: 0.3740 - val_accuracy: 0.9725 - val_auc: 0.9947 - lr: 7.6794e-04
Epoch 18/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3727 - accuracy: 0.9705 - auc: 0.9956 - val_loss: 0.3886 - val_accuracy: 0.9633 - val_auc: 0.9936 - lr: 7.4090e-04
Epoch 19/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3687 - accuracy: 0.9715 - auc: 0.9971 - val_loss: 0.3837 - val_accuracy: 0.9633 - val_auc: 0.9985 - lr: 7.1292e-04
Epoch 20/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3917 - accuracy: 0.9603 - auc: 0.9897 - val_loss: 0.3635 - val_accuracy: 0.9633 - val_auc: 0.9983 - lr: 6.8409e-04
Epoch 21/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3697 - accuracy: 0.9715 - auc: 0.9953 - val_loss: 0.3852 - val_accuracy: 0.9633 - val_auc: 0.9988 - lr: 6.5454e-04
Epoch 22/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3784 - accuracy: 0.9664 - auc: 0.9929 - val_loss: 0.3903 - val_accuracy: 0.9450 - val_auc: 1.0000 - lr: 6.2438e-04
Epoch 23/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3578 - accuracy: 0.9776 - auc: 0.9974 - val_loss: 0.3763 - val_accuracy: 0.9633 - val_auc: 0.9993 - lr: 5.9373e-04
Epoch 24/300
31/31 [==============================] - ETA: 0s - loss: 0.3445 - accuracy: 0.9817 - auc: 0.9987
Epoch 24: AUC improved from 0.9947 to 1.0000 at same accuracy 0.9725, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.3445 - accuracy: 0.9817 - auc: 0.9987 - val_loss: 0.3435 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 5.6271e-04
Epoch 25/300
30/31 [============================>.] - ETA: 0s - loss: 0.3599 - accuracy: 0.9781 - auc: 0.9951
Epoch 25: accuracy improved from 0.9725 to 0.9908, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.3597 - accuracy: 0.9786 - auc: 0.9952 - val_loss: 0.3300 - val_accuracy: 0.9908 - val_auc: 0.9983 - lr: 5.3144e-04
Epoch 26/300
30/31 [============================>.] - ETA: 0s - loss: 0.3512 - accuracy: 0.9844 - auc: 0.9970
Epoch 26: AUC improved from 0.9983 to 0.9990 at same accuracy 0.9908, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.3507 - accuracy: 0.9847 - auc: 0.9971 - val_loss: 0.3266 - val_accuracy: 0.9908 - val_auc: 0.9990 - lr: 5.0005e-04
Epoch 27/300
31/31 [==============================] - ETA: 0s - loss: 0.3571 - accuracy: 0.9776 - auc: 0.9959
Epoch 27: AUC improved from 0.9990 to 0.9993 at same accuracy 0.9908, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.3571 - accuracy: 0.9776 - auc: 0.9959 - val_loss: 0.3315 - val_accuracy: 0.9908 - val_auc: 0.9993 - lr: 4.6866e-04
Epoch 28/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3481 - accuracy: 0.9868 - auc: 0.9967 - val_loss: 0.3323 - val_accuracy: 0.9908 - val_auc: 0.9986 - lr: 4.3739e-04
Epoch 29/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3675 - accuracy: 0.9725 - auc: 0.9928 - val_loss: 0.3422 - val_accuracy: 0.9908 - val_auc: 0.9971 - lr: 4.0637e-04
Epoch 30/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3452 - accuracy: 0.9817 - auc: 0.9979 - val_loss: 0.3315 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 3.7572e-04
Epoch 31/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3495 - accuracy: 0.9837 - auc: 0.9959 - val_loss: 0.3312 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 3.4556e-04
Epoch 32/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3392 - accuracy: 0.9858 - auc: 0.9976 - val_loss: 0.3462 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 3.1601e-04
Epoch 33/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3344 - accuracy: 0.9868 - auc: 0.9993 - val_loss: 0.3488 - val_accuracy: 0.9817 - val_auc: 0.9993 - lr: 2.8718e-04
Epoch 34/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3300 - accuracy: 0.9939 - auc: 0.9992 - val_loss: 0.3443 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 2.5920e-04
Epoch 35/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3518 - accuracy: 0.9776 - auc: 0.9965 - val_loss: 0.3425 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 2.3216e-04
Epoch 36/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3292 - accuracy: 0.9908 - auc: 0.9988 - val_loss: 0.3443 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 2.0619e-04
Epoch 37/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3335 - accuracy: 0.9868 - auc: 0.9990 - val_loss: 0.3511 - val_accuracy: 0.9725 - val_auc: 0.9997 - lr: 1.8137e-04
Epoch 38/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3438 - accuracy: 0.9837 - auc: 0.9972 - val_loss: 0.3573 - val_accuracy: 0.9633 - val_auc: 0.9993 - lr: 1.5781e-04
Epoch 39/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3273 - accuracy: 0.9929 - auc: 0.9987 - val_loss: 0.3502 - val_accuracy: 0.9633 - val_auc: 0.9997 - lr: 1.3560e-04
Epoch 40/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3322 - accuracy: 0.9858 - auc: 0.9988 - val_loss: 0.3503 - val_accuracy: 0.9633 - val_auc: 0.9997 - lr: 1.1483e-04
Epoch 41/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3303 - accuracy: 0.9919 - auc: 0.9986 - val_loss: 0.3465 - val_accuracy: 0.9725 - val_auc: 0.9997 - lr: 9.5582e-05
Epoch 42/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3307 - accuracy: 0.9898 - auc: 0.9990 - val_loss: 0.3422 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 7.7928e-05
Epoch 43/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3365 - accuracy: 0.9878 - auc: 0.9981 - val_loss: 0.3434 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 6.1940e-05
Epoch 44/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3251 - accuracy: 0.9929 - auc: 0.9997 - val_loss: 0.3484 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 4.7682e-05
Epoch 45/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3380 - accuracy: 0.9888 - auc: 0.9985 - val_loss: 0.3476 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 3.5208e-05
Epoch 46/300
31/31 [==============================] - ETA: 0s - loss: 0.3138 - accuracy: 0.9980 - auc: 0.9999
Epoch 46: ReduceLROnPlateau reducing learning rate to 1.2284647709748242e-05.
31/31 [==============================] - 1s 43ms/step - loss: 0.3138 - accuracy: 0.9980 - auc: 0.9999 - val_loss: 0.3447 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 2.4569e-05
Epoch 47/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3243 - accuracy: 0.9908 - auc: 0.9998 - val_loss: 0.3436 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 1.5807e-05
Epoch 48/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3372 - accuracy: 0.9888 - auc: 0.9967 - val_loss: 0.3431 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 8.9555e-06
Epoch 49/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3230 - accuracy: 0.9919 - auc: 0.9993 - val_loss: 0.3419 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 4.0423e-06
Epoch 50/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3297 - accuracy: 0.9898 - auc: 0.9987 - val_loss: 0.3424 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 1.0865e-06
Epoch 51/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3563 - accuracy: 0.9797 - auc: 0.9938 - val_loss: 0.3982 - val_accuracy: 0.9541 - val_auc: 0.9961 - lr: 0.0010
Epoch 52/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3447 - accuracy: 0.9807 - auc: 0.9969 - val_loss: 0.3994 - val_accuracy: 0.9358 - val_auc: 0.9968 - lr: 9.9901e-04
Epoch 53/300
31/31 [==============================] - 1s 47ms/step - loss: 0.3751 - accuracy: 0.9644 - auc: 0.9904 - val_loss: 0.3956 - val_accuracy: 0.9541 - val_auc: 0.9937 - lr: 9.9606e-04
Epoch 54/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3858 - accuracy: 0.9644 - auc: 0.9865 - val_loss: 0.3662 - val_accuracy: 0.9633 - val_auc: 0.9980 - lr: 9.9114e-04
Epoch 55/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3404 - accuracy: 0.9827 - auc: 0.9966 - val_loss: 0.3552 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 9.8429e-04
Epoch 56/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3511 - accuracy: 0.9766 - auc: 0.9941 - val_loss: 0.3173 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 9.7553e-04
Epoch 57/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3340 - accuracy: 0.9837 - auc: 0.9963 - val_loss: 0.3668 - val_accuracy: 0.9541 - val_auc: 1.0000 - lr: 9.6489e-04
Epoch 58/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3281 - accuracy: 0.9858 - auc: 0.9984 - val_loss: 0.4071 - val_accuracy: 0.9358 - val_auc: 0.9986 - lr: 9.5242e-04
Epoch 59/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3276 - accuracy: 0.9878 - auc: 0.9970 - val_loss: 0.3383 - val_accuracy: 0.9725 - val_auc: 0.9997 - lr: 9.3816e-04
Epoch 60/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3361 - accuracy: 0.9797 - auc: 0.9961 - val_loss: 0.3323 - val_accuracy: 0.9725 - val_auc: 0.9986 - lr: 9.2217e-04
Epoch 61/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3527 - accuracy: 0.9725 - auc: 0.9927 - val_loss: 0.3948 - val_accuracy: 0.9633 - val_auc: 0.9936 - lr: 9.0452e-04
Epoch 62/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3372 - accuracy: 0.9746 - auc: 0.9968 - val_loss: 0.3575 - val_accuracy: 0.9725 - val_auc: 0.9976 - lr: 8.8527e-04
Epoch 63/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3376 - accuracy: 0.9746 - auc: 0.9960 - val_loss: 0.3482 - val_accuracy: 0.9725 - val_auc: 0.9956 - lr: 8.6450e-04
Epoch 64/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3486 - accuracy: 0.9725 - auc: 0.9929 - val_loss: 0.3527 - val_accuracy: 0.9725 - val_auc: 0.9980 - lr: 8.4229e-04
Epoch 65/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3268 - accuracy: 0.9878 - auc: 0.9955 - val_loss: 0.3432 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 8.1873e-04
Epoch 66/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3160 - accuracy: 0.9888 - auc: 0.9982 - val_loss: 0.3150 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 7.9391e-04
Epoch 67/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3194 - accuracy: 0.9847 - auc: 0.9978 - val_loss: 0.3216 - val_accuracy: 0.9817 - val_auc: 0.9986 - lr: 7.6794e-04
Epoch 68/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3231 - accuracy: 0.9837 - auc: 0.9970 - val_loss: 0.3727 - val_accuracy: 0.9541 - val_auc: 0.9980 - lr: 7.4090e-04
Epoch 69/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3069 - accuracy: 0.9908 - auc: 0.9993 - val_loss: 0.3458 - val_accuracy: 0.9633 - val_auc: 0.9978 - lr: 7.1292e-04
Epoch 70/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3083 - accuracy: 0.9878 - auc: 0.9994 - val_loss: 0.3519 - val_accuracy: 0.9633 - val_auc: 0.9947 - lr: 6.8409e-04
Epoch 71/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3195 - accuracy: 0.9827 - auc: 0.9970 - val_loss: 0.3238 - val_accuracy: 0.9817 - val_auc: 0.9995 - lr: 6.5454e-04
Epoch 72/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3030 - accuracy: 0.9949 - auc: 0.9991 - val_loss: 0.3213 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 6.2438e-04
Epoch 73/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2993 - accuracy: 0.9959 - auc: 0.9997 - val_loss: 0.3164 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 5.9373e-04
Epoch 74/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2972 - accuracy: 0.9949 - auc: 0.9991 - val_loss: 0.3399 - val_accuracy: 0.9541 - val_auc: 1.0000 - lr: 5.6271e-04
Epoch 75/300
31/31 [==============================] - 1s 46ms/step - loss: 0.2950 - accuracy: 0.9959 - auc: 0.9991 - val_loss: 0.3483 - val_accuracy: 0.9541 - val_auc: 0.9997 - lr: 5.3144e-04
Epoch 76/300
31/31 [==============================] - 1s 46ms/step - loss: 0.2959 - accuracy: 0.9949 - auc: 0.9997 - val_loss: 0.3302 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 5.0005e-04
Epoch 77/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2950 - accuracy: 0.9939 - auc: 0.9994 - val_loss: 0.3386 - val_accuracy: 0.9725 - val_auc: 0.9995 - lr: 4.6866e-04
Epoch 78/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2873 - accuracy: 0.9949 - auc: 1.0000 - val_loss: 0.3422 - val_accuracy: 0.9725 - val_auc: 0.9995 - lr: 4.3739e-04
Epoch 79/300
31/31 [==============================] - 1s 47ms/step - loss: 0.2895 - accuracy: 0.9959 - auc: 0.9994 - val_loss: 0.3896 - val_accuracy: 0.9358 - val_auc: 0.9997 - lr: 4.0637e-04
Epoch 80/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2983 - accuracy: 0.9919 - auc: 0.9987 - val_loss: 0.3455 - val_accuracy: 0.9633 - val_auc: 1.0000 - lr: 3.7572e-04
Epoch 81/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2938 - accuracy: 0.9939 - auc: 0.9997 - val_loss: 0.3182 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 3.4556e-04
Epoch 82/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2921 - accuracy: 0.9959 - auc: 0.9994 - val_loss: 0.3139 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 3.1601e-04
Epoch 83/300
31/31 [==============================] - 1s 46ms/step - loss: 0.2850 - accuracy: 0.9980 - auc: 0.9999 - val_loss: 0.3134 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 2.8718e-04
Epoch 84/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2887 - accuracy: 0.9969 - auc: 0.9991 - val_loss: 0.2992 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 2.5920e-04
Epoch 85/300
30/31 [============================>.] - ETA: 0s - loss: 0.2834 - accuracy: 0.9969 - auc: 0.9999
Epoch 85: AUC improved from 0.9993 to 1.0000 at same accuracy 0.9908, saving model to models/ALL_fold9_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.2846 - accuracy: 0.9959 - auc: 0.9999 - val_loss: 0.2934 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 2.3216e-04
Epoch 85: early stopping

Restoring best model from epoch 85 with accuracy 0.9908 and AUC 1.0000

--- Fold 9 Results (threshold=0.5) ---
**ACCURACY: 0.9908**
AUC: 1.0000
Sensitivity (Recall): 0.9831
Precision: 1.0000
F1-Score: 0.9915
Specificity: 1.0000

============================================================
FOLD 10/10
============================================================

Training fold 10 (selecting best model by accuracy, then AUC)...
Epoch 1/300
31/31 [==============================] - ETA: 0s - loss: 0.9927 - accuracy: 0.5473 - auc: 0.5797
Epoch 1: accuracy improved from -inf to 0.6789, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 10s 77ms/step - loss: 0.9927 - accuracy: 0.5473 - auc: 0.5797 - val_loss: 0.8264 - val_accuracy: 0.6789 - val_auc: 0.7863 - lr: 0.0010
Epoch 2/300
31/31 [==============================] - ETA: 0s - loss: 0.8677 - accuracy: 0.5626 - auc: 0.6613
Epoch 2: accuracy improved from 0.6789 to 0.7615, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.8677 - accuracy: 0.5626 - auc: 0.6613 - val_loss: 0.7718 - val_accuracy: 0.7615 - val_auc: 0.8368 - lr: 9.9901e-04
Epoch 3/300
31/31 [==============================] - 1s 43ms/step - loss: 0.7942 - accuracy: 0.6592 - auc: 0.7411 - val_loss: 0.7571 - val_accuracy: 0.7339 - val_auc: 0.8395 - lr: 9.9606e-04
Epoch 4/300
31/31 [==============================] - 1s 44ms/step - loss: 0.7399 - accuracy: 0.7243 - auc: 0.7996 - val_loss: 0.7524 - val_accuracy: 0.7339 - val_auc: 0.8669 - lr: 9.9114e-04
Epoch 5/300
31/31 [==============================] - 1s 46ms/step - loss: 0.7038 - accuracy: 0.7813 - auc: 0.8492 - val_loss: 0.7467 - val_accuracy: 0.7248 - val_auc: 0.9125 - lr: 9.8429e-04
Epoch 6/300
31/31 [==============================] - 1s 44ms/step - loss: 0.6748 - accuracy: 0.7976 - auc: 0.8688 - val_loss: 0.7297 - val_accuracy: 0.7431 - val_auc: 0.9420 - lr: 9.7553e-04
Epoch 7/300
31/31 [==============================] - ETA: 0s - loss: 0.6395 - accuracy: 0.8210 - auc: 0.8981
Epoch 7: AUC improved from 0.8368 to 0.9475 at same accuracy 0.7615, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.6395 - accuracy: 0.8210 - auc: 0.8981 - val_loss: 0.6808 - val_accuracy: 0.7615 - val_auc: 0.9475 - lr: 9.6489e-04
Epoch 8/300
31/31 [==============================] - ETA: 0s - loss: 0.5834 - accuracy: 0.8678 - auc: 0.9388
Epoch 8: accuracy improved from 0.7615 to 0.7798, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.5834 - accuracy: 0.8678 - auc: 0.9388 - val_loss: 0.6623 - val_accuracy: 0.7798 - val_auc: 0.9585 - lr: 9.5242e-04
Epoch 9/300
31/31 [==============================] - ETA: 0s - loss: 0.5784 - accuracy: 0.8606 - auc: 0.9370
Epoch 9: accuracy improved from 0.7798 to 0.8073, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 2s 51ms/step - loss: 0.5784 - accuracy: 0.8606 - auc: 0.9370 - val_loss: 0.6300 - val_accuracy: 0.8073 - val_auc: 0.9742 - lr: 9.3816e-04
Epoch 10/300
30/31 [============================>.] - ETA: 0s - loss: 0.5373 - accuracy: 0.8927 - auc: 0.9568
Epoch 10: accuracy improved from 0.8073 to 0.8165, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 2s 49ms/step - loss: 0.5360 - accuracy: 0.8932 - auc: 0.9578 - val_loss: 0.6421 - val_accuracy: 0.8165 - val_auc: 0.9756 - lr: 9.2217e-04
Epoch 11/300
31/31 [==============================] - ETA: 0s - loss: 0.4920 - accuracy: 0.9217 - auc: 0.9710
Epoch 11: accuracy improved from 0.8165 to 0.8624, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.4920 - accuracy: 0.9217 - auc: 0.9710 - val_loss: 0.5607 - val_accuracy: 0.8624 - val_auc: 0.9832 - lr: 9.0452e-04
Epoch 12/300
31/31 [==============================] - 1s 44ms/step - loss: 0.4801 - accuracy: 0.9268 - auc: 0.9689 - val_loss: 0.5636 - val_accuracy: 0.8532 - val_auc: 0.9815 - lr: 8.8527e-04
Epoch 13/300
30/31 [============================>.] - ETA: 0s - loss: 0.4736 - accuracy: 0.9187 - auc: 0.9749
Epoch 13: accuracy improved from 0.8624 to 0.8807, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.4780 - accuracy: 0.9145 - auc: 0.9728 - val_loss: 0.5031 - val_accuracy: 0.8807 - val_auc: 0.9858 - lr: 8.6450e-04
Epoch 14/300
31/31 [==============================] - ETA: 0s - loss: 0.4493 - accuracy: 0.9349 - auc: 0.9814
Epoch 14: accuracy improved from 0.8807 to 0.8899, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 2s 52ms/step - loss: 0.4493 - accuracy: 0.9349 - auc: 0.9814 - val_loss: 0.4918 - val_accuracy: 0.8899 - val_auc: 0.9914 - lr: 8.4229e-04
Epoch 15/300
30/31 [============================>.] - ETA: 0s - loss: 0.4385 - accuracy: 0.9490 - auc: 0.9814
Epoch 15: accuracy improved from 0.8899 to 0.8991, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 2s 52ms/step - loss: 0.4457 - accuracy: 0.9461 - auc: 0.9787 - val_loss: 0.4698 - val_accuracy: 0.8991 - val_auc: 0.9919 - lr: 8.1873e-04
Epoch 16/300
31/31 [==============================] - 1s 45ms/step - loss: 0.4242 - accuracy: 0.9532 - auc: 0.9850 - val_loss: 0.4734 - val_accuracy: 0.8899 - val_auc: 0.9924 - lr: 7.9391e-04
Epoch 17/300
31/31 [==============================] - ETA: 0s - loss: 0.4019 - accuracy: 0.9634 - auc: 0.9919
Epoch 17: accuracy improved from 0.8991 to 0.9174, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 2s 51ms/step - loss: 0.4019 - accuracy: 0.9634 - auc: 0.9919 - val_loss: 0.4587 - val_accuracy: 0.9174 - val_auc: 0.9919 - lr: 7.6794e-04
Epoch 18/300
31/31 [==============================] - 1s 47ms/step - loss: 0.4025 - accuracy: 0.9603 - auc: 0.9892 - val_loss: 0.4460 - val_accuracy: 0.9083 - val_auc: 0.9922 - lr: 7.4090e-04
Epoch 19/300
31/31 [==============================] - ETA: 0s - loss: 0.3701 - accuracy: 0.9797 - auc: 0.9975
Epoch 19: accuracy improved from 0.9174 to 0.9358, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 2s 51ms/step - loss: 0.3701 - accuracy: 0.9797 - auc: 0.9975 - val_loss: 0.4435 - val_accuracy: 0.9358 - val_auc: 0.9929 - lr: 7.1292e-04
Epoch 20/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3894 - accuracy: 0.9695 - auc: 0.9899 - val_loss: 0.5166 - val_accuracy: 0.8807 - val_auc: 0.9869 - lr: 6.8409e-04
Epoch 21/300
31/31 [==============================] - 1s 47ms/step - loss: 0.3813 - accuracy: 0.9705 - auc: 0.9928 - val_loss: 0.4848 - val_accuracy: 0.8991 - val_auc: 0.9895 - lr: 6.5454e-04
Epoch 22/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3497 - accuracy: 0.9847 - auc: 0.9984 - val_loss: 0.4574 - val_accuracy: 0.9174 - val_auc: 0.9936 - lr: 6.2438e-04
Epoch 23/300
30/31 [============================>.] - ETA: 0s - loss: 0.3589 - accuracy: 0.9844 - auc: 0.9968
Epoch 23: accuracy improved from 0.9358 to 0.9541, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.3581 - accuracy: 0.9847 - auc: 0.9970 - val_loss: 0.4153 - val_accuracy: 0.9541 - val_auc: 0.9951 - lr: 5.9373e-04
Epoch 24/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3550 - accuracy: 0.9786 - auc: 0.9975 - val_loss: 0.4569 - val_accuracy: 0.9266 - val_auc: 0.9925 - lr: 5.6271e-04
Epoch 25/300
31/31 [==============================] - ETA: 0s - loss: 0.3624 - accuracy: 0.9736 - auc: 0.9958
Epoch 25: AUC improved from 0.9951 to 0.9966 at same accuracy 0.9541, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 2s 52ms/step - loss: 0.3624 - accuracy: 0.9736 - auc: 0.9958 - val_loss: 0.4016 - val_accuracy: 0.9541 - val_auc: 0.9966 - lr: 5.3144e-04
Epoch 26/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3619 - accuracy: 0.9756 - auc: 0.9958 - val_loss: 0.4214 - val_accuracy: 0.9358 - val_auc: 0.9953 - lr: 5.0005e-04
Epoch 27/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3494 - accuracy: 0.9807 - auc: 0.9983 - val_loss: 0.4051 - val_accuracy: 0.9450 - val_auc: 0.9980 - lr: 4.6866e-04
Epoch 28/300
30/31 [============================>.] - ETA: 0s - loss: 0.3543 - accuracy: 0.9812 - auc: 0.9956
Epoch 28: AUC improved from 0.9966 to 0.9998 at same accuracy 0.9541, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 2s 50ms/step - loss: 0.3533 - accuracy: 0.9817 - auc: 0.9957 - val_loss: 0.3787 - val_accuracy: 0.9541 - val_auc: 0.9998 - lr: 4.3739e-04
Epoch 29/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3436 - accuracy: 0.9878 - auc: 0.9983 - val_loss: 0.4098 - val_accuracy: 0.9450 - val_auc: 0.9998 - lr: 4.0637e-04
Epoch 30/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3645 - accuracy: 0.9776 - auc: 0.9932 - val_loss: 0.4251 - val_accuracy: 0.9450 - val_auc: 0.9973 - lr: 3.7572e-04
Epoch 31/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3651 - accuracy: 0.9746 - auc: 0.9938 - val_loss: 0.3941 - val_accuracy: 0.9450 - val_auc: 0.9986 - lr: 3.4556e-04
Epoch 32/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3433 - accuracy: 0.9837 - auc: 0.9983 - val_loss: 0.4125 - val_accuracy: 0.9450 - val_auc: 0.9969 - lr: 3.1601e-04
Epoch 33/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3376 - accuracy: 0.9878 - auc: 0.9990 - val_loss: 0.4167 - val_accuracy: 0.9358 - val_auc: 0.9966 - lr: 2.8718e-04
Epoch 34/300
31/31 [==============================] - ETA: 0s - loss: 0.3504 - accuracy: 0.9776 - auc: 0.9981
Epoch 34: accuracy improved from 0.9541 to 0.9633, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.3504 - accuracy: 0.9776 - auc: 0.9981 - val_loss: 0.3826 - val_accuracy: 0.9633 - val_auc: 0.9978 - lr: 2.5920e-04
Epoch 35/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3608 - accuracy: 0.9786 - auc: 0.9953 - val_loss: 0.3967 - val_accuracy: 0.9450 - val_auc: 0.9980 - lr: 2.3216e-04
Epoch 36/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3457 - accuracy: 0.9847 - auc: 0.9972 - val_loss: 0.3815 - val_accuracy: 0.9541 - val_auc: 0.9983 - lr: 2.0619e-04
Epoch 37/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3530 - accuracy: 0.9797 - auc: 0.9959 - val_loss: 0.3823 - val_accuracy: 0.9541 - val_auc: 0.9981 - lr: 1.8137e-04
Epoch 38/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3331 - accuracy: 0.9878 - auc: 0.9993 - val_loss: 0.4081 - val_accuracy: 0.9450 - val_auc: 0.9976 - lr: 1.5781e-04
Epoch 39/300
31/31 [==============================] - 1s 46ms/step - loss: 0.3495 - accuracy: 0.9786 - auc: 0.9975 - val_loss: 0.3983 - val_accuracy: 0.9450 - val_auc: 0.9980 - lr: 1.3560e-04
Epoch 40/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3328 - accuracy: 0.9898 - auc: 0.9986 - val_loss: 0.3996 - val_accuracy: 0.9450 - val_auc: 0.9980 - lr: 1.1483e-04
Epoch 41/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3379 - accuracy: 0.9868 - auc: 0.9979 - val_loss: 0.3915 - val_accuracy: 0.9541 - val_auc: 0.9980 - lr: 9.5582e-05
Epoch 42/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3259 - accuracy: 0.9949 - auc: 0.9996 - val_loss: 0.3797 - val_accuracy: 0.9541 - val_auc: 0.9985 - lr: 7.7928e-05
Epoch 43/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3450 - accuracy: 0.9837 - auc: 0.9963 - val_loss: 0.3969 - val_accuracy: 0.9541 - val_auc: 0.9983 - lr: 6.1940e-05
Epoch 44/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3338 - accuracy: 0.9888 - auc: 0.9990 - val_loss: 0.3913 - val_accuracy: 0.9541 - val_auc: 0.9981 - lr: 4.7682e-05
Epoch 45/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3287 - accuracy: 0.9919 - auc: 0.9989 - val_loss: 0.3904 - val_accuracy: 0.9541 - val_auc: 0.9983 - lr: 3.5208e-05
Epoch 46/300
31/31 [==============================] - ETA: 0s - loss: 0.3396 - accuracy: 0.9868 - auc: 0.9969
Epoch 46: AUC improved from 0.9978 to 0.9985 at same accuracy 0.9633, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.3396 - accuracy: 0.9868 - auc: 0.9969 - val_loss: 0.3845 - val_accuracy: 0.9633 - val_auc: 0.9985 - lr: 2.4569e-05
Epoch 47/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3303 - accuracy: 0.9908 - auc: 0.9990 - val_loss: 0.3836 - val_accuracy: 0.9633 - val_auc: 0.9985 - lr: 1.5807e-05
Epoch 48/300
30/31 [============================>.] - ETA: 0s - loss: 0.3290 - accuracy: 0.9948 - auc: 0.9995
Epoch 48: ReduceLROnPlateau reducing learning rate to 4.477744369069114e-06.
31/31 [==============================] - 1s 45ms/step - loss: 0.3290 - accuracy: 0.9949 - auc: 0.9995 - val_loss: 0.3850 - val_accuracy: 0.9633 - val_auc: 0.9985 - lr: 8.9555e-06
Epoch 49/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3416 - accuracy: 0.9837 - auc: 0.9986 - val_loss: 0.3856 - val_accuracy: 0.9633 - val_auc: 0.9985 - lr: 4.0423e-06
Epoch 50/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3325 - accuracy: 0.9898 - auc: 0.9988 - val_loss: 0.3845 - val_accuracy: 0.9633 - val_auc: 0.9985 - lr: 1.0865e-06
Epoch 51/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3500 - accuracy: 0.9756 - auc: 0.9973 - val_loss: 0.4804 - val_accuracy: 0.9174 - val_auc: 0.9924 - lr: 0.0010
Epoch 52/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3694 - accuracy: 0.9715 - auc: 0.9904 - val_loss: 0.4866 - val_accuracy: 0.9266 - val_auc: 0.9834 - lr: 9.9901e-04
Epoch 53/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3703 - accuracy: 0.9685 - auc: 0.9924 - val_loss: 0.4774 - val_accuracy: 0.9174 - val_auc: 0.9907 - lr: 9.9606e-04
Epoch 54/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3585 - accuracy: 0.9705 - auc: 0.9953 - val_loss: 0.4742 - val_accuracy: 0.9266 - val_auc: 0.9888 - lr: 9.9114e-04
Epoch 55/300
30/31 [============================>.] - ETA: 0s - loss: 0.3555 - accuracy: 0.9781 - auc: 0.9939
Epoch 55: accuracy improved from 0.9633 to 0.9817, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 1s 47ms/step - loss: 0.3545 - accuracy: 0.9786 - auc: 0.9941 - val_loss: 0.3355 - val_accuracy: 0.9817 - val_auc: 0.9988 - lr: 9.8429e-04
Epoch 56/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3600 - accuracy: 0.9705 - auc: 0.9937 - val_loss: 0.4473 - val_accuracy: 0.9358 - val_auc: 0.9919 - lr: 9.7553e-04
Epoch 57/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3276 - accuracy: 0.9878 - auc: 0.9986 - val_loss: 0.4469 - val_accuracy: 0.9450 - val_auc: 0.9954 - lr: 9.6489e-04
Epoch 58/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3359 - accuracy: 0.9807 - auc: 0.9972 - val_loss: 0.3778 - val_accuracy: 0.9633 - val_auc: 0.9975 - lr: 9.5242e-04
Epoch 59/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3244 - accuracy: 0.9898 - auc: 0.9981 - val_loss: 0.3835 - val_accuracy: 0.9450 - val_auc: 0.9966 - lr: 9.3816e-04
Epoch 60/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3579 - accuracy: 0.9695 - auc: 0.9923 - val_loss: 0.3358 - val_accuracy: 0.9725 - val_auc: 0.9980 - lr: 9.2217e-04
Epoch 61/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3432 - accuracy: 0.9776 - auc: 0.9953 - val_loss: 0.4360 - val_accuracy: 0.9358 - val_auc: 0.9922 - lr: 9.0452e-04
Epoch 62/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3266 - accuracy: 0.9858 - auc: 0.9971 - val_loss: 0.3397 - val_accuracy: 0.9817 - val_auc: 0.9969 - lr: 8.8527e-04
Epoch 63/300
31/31 [==============================] - 1s 45ms/step - loss: 0.3281 - accuracy: 0.9868 - auc: 0.9964 - val_loss: 0.3614 - val_accuracy: 0.9633 - val_auc: 0.9969 - lr: 8.6450e-04
Epoch 64/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3397 - accuracy: 0.9797 - auc: 0.9956 - val_loss: 0.3468 - val_accuracy: 0.9725 - val_auc: 0.9992 - lr: 8.4229e-04
Epoch 65/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3311 - accuracy: 0.9786 - auc: 0.9977 - val_loss: 0.3273 - val_accuracy: 0.9817 - val_auc: 0.9983 - lr: 8.1873e-04
Epoch 66/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3145 - accuracy: 0.9908 - auc: 0.9983 - val_loss: 0.3307 - val_accuracy: 0.9725 - val_auc: 0.9988 - lr: 7.9391e-04
Epoch 67/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3109 - accuracy: 0.9908 - auc: 0.9996 - val_loss: 0.3208 - val_accuracy: 0.9817 - val_auc: 0.9986 - lr: 7.6794e-04
Epoch 68/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3151 - accuracy: 0.9878 - auc: 0.9988 - val_loss: 0.3294 - val_accuracy: 0.9633 - val_auc: 0.9985 - lr: 7.4090e-04
Epoch 69/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3114 - accuracy: 0.9908 - auc: 0.9976 - val_loss: 0.3335 - val_accuracy: 0.9633 - val_auc: 0.9986 - lr: 7.1292e-04
Epoch 70/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3057 - accuracy: 0.9929 - auc: 0.9990 - val_loss: 0.3633 - val_accuracy: 0.9633 - val_auc: 0.9975 - lr: 6.8409e-04
Epoch 71/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3074 - accuracy: 0.9929 - auc: 0.9986 - val_loss: 0.3502 - val_accuracy: 0.9541 - val_auc: 0.9976 - lr: 6.5454e-04
Epoch 72/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3031 - accuracy: 0.9919 - auc: 0.9994 - val_loss: 0.3641 - val_accuracy: 0.9633 - val_auc: 0.9976 - lr: 6.2438e-04
Epoch 73/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3020 - accuracy: 0.9929 - auc: 0.9987 - val_loss: 0.3174 - val_accuracy: 0.9725 - val_auc: 0.9997 - lr: 5.9373e-04
Epoch 74/300
30/31 [============================>.] - ETA: 0s - loss: 0.3078 - accuracy: 0.9906 - auc: 0.9980
Epoch 74: AUC improved from 0.9988 to 1.0000 at same accuracy 0.9817, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.3077 - accuracy: 0.9908 - auc: 0.9981 - val_loss: 0.3071 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 5.6271e-04
Epoch 75/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2988 - accuracy: 0.9908 - auc: 0.9983 - val_loss: 0.3219 - val_accuracy: 0.9725 - val_auc: 0.9998 - lr: 5.3144e-04
Epoch 76/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3062 - accuracy: 0.9919 - auc: 0.9984 - val_loss: 0.3475 - val_accuracy: 0.9725 - val_auc: 0.9981 - lr: 5.0005e-04
Epoch 77/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2918 - accuracy: 0.9939 - auc: 1.0000 - val_loss: 0.3409 - val_accuracy: 0.9725 - val_auc: 0.9983 - lr: 4.6866e-04
Epoch 78/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2926 - accuracy: 0.9949 - auc: 0.9998 - val_loss: 0.3654 - val_accuracy: 0.9633 - val_auc: 0.9980 - lr: 4.3739e-04
Epoch 79/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2966 - accuracy: 0.9919 - auc: 0.9995 - val_loss: 0.3363 - val_accuracy: 0.9725 - val_auc: 0.9998 - lr: 4.0637e-04
Epoch 80/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2920 - accuracy: 0.9949 - auc: 0.9994 - val_loss: 0.3253 - val_accuracy: 0.9817 - val_auc: 0.9988 - lr: 3.7572e-04
Epoch 81/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2907 - accuracy: 0.9969 - auc: 0.9993 - val_loss: 0.3220 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 3.4556e-04
Epoch 82/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2888 - accuracy: 0.9939 - auc: 0.9999 - val_loss: 0.3222 - val_accuracy: 0.9817 - val_auc: 0.9986 - lr: 3.1601e-04
Epoch 83/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2871 - accuracy: 0.9969 - auc: 0.9998 - val_loss: 0.3217 - val_accuracy: 0.9817 - val_auc: 0.9988 - lr: 2.8718e-04
Epoch 84/300
31/31 [==============================] - 1s 46ms/step - loss: 0.2922 - accuracy: 0.9929 - auc: 0.9997 - val_loss: 0.3009 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 2.5920e-04
Epoch 85/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3024 - accuracy: 0.9868 - auc: 0.9973 - val_loss: 0.3123 - val_accuracy: 0.9725 - val_auc: 0.9997 - lr: 2.3216e-04
Epoch 86/300
31/31 [==============================] - 1s 46ms/step - loss: 0.2948 - accuracy: 0.9929 - auc: 0.9994 - val_loss: 0.3582 - val_accuracy: 0.9541 - val_auc: 0.9995 - lr: 2.0619e-04
Epoch 87/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2878 - accuracy: 0.9959 - auc: 0.9996 - val_loss: 0.3497 - val_accuracy: 0.9541 - val_auc: 0.9997 - lr: 1.8137e-04
Epoch 88/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2874 - accuracy: 0.9969 - auc: 0.9992 - val_loss: 0.3467 - val_accuracy: 0.9633 - val_auc: 0.9995 - lr: 1.5781e-04
Epoch 89/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2943 - accuracy: 0.9908 - auc: 0.9988 - val_loss: 0.3432 - val_accuracy: 0.9633 - val_auc: 0.9992 - lr: 1.3560e-04
Epoch 90/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2815 - accuracy: 0.9969 - auc: 1.0000 - val_loss: 0.3520 - val_accuracy: 0.9633 - val_auc: 0.9990 - lr: 1.1483e-04
Epoch 91/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2848 - accuracy: 0.9959 - auc: 0.9995 - val_loss: 0.3533 - val_accuracy: 0.9633 - val_auc: 0.9992 - lr: 9.5582e-05
Epoch 92/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2883 - accuracy: 0.9949 - auc: 0.9996 - val_loss: 0.3516 - val_accuracy: 0.9633 - val_auc: 0.9995 - lr: 7.7928e-05
Epoch 93/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2914 - accuracy: 0.9939 - auc: 0.9992 - val_loss: 0.3425 - val_accuracy: 0.9633 - val_auc: 0.9995 - lr: 6.1940e-05
Epoch 94/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2893 - accuracy: 0.9969 - auc: 0.9985 - val_loss: 0.3363 - val_accuracy: 0.9633 - val_auc: 0.9997 - lr: 4.7682e-05
Epoch 95/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2869 - accuracy: 0.9959 - auc: 0.9998 - val_loss: 0.3353 - val_accuracy: 0.9633 - val_auc: 0.9997 - lr: 3.5208e-05
Epoch 96/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2876 - accuracy: 0.9949 - auc: 0.9990 - val_loss: 0.3349 - val_accuracy: 0.9633 - val_auc: 0.9997 - lr: 2.4569e-05
Epoch 97/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2844 - accuracy: 0.9969 - auc: 0.9998 - val_loss: 0.3345 - val_accuracy: 0.9633 - val_auc: 0.9997 - lr: 1.5807e-05
Epoch 98/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2810 - accuracy: 0.9990 - auc: 0.9997 - val_loss: 0.3343 - val_accuracy: 0.9633 - val_auc: 0.9997 - lr: 8.9555e-06
Epoch 99/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2886 - accuracy: 0.9969 - auc: 0.9980 - val_loss: 0.3323 - val_accuracy: 0.9633 - val_auc: 0.9997 - lr: 4.0423e-06
Epoch 100/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2828 - accuracy: 0.9949 - auc: 0.9999 - val_loss: 0.3337 - val_accuracy: 0.9633 - val_auc: 0.9997 - lr: 1.0865e-06
Epoch 101/300
31/31 [==============================] - ETA: 0s - loss: 0.2841 - accuracy: 0.9969 - auc: 0.9992
Epoch 101: accuracy improved from 0.9817 to 0.9908, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.2841 - accuracy: 0.9969 - auc: 0.9992 - val_loss: 0.2871 - val_accuracy: 0.9908 - val_auc: 0.9998 - lr: 0.0010
Epoch 102/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2931 - accuracy: 0.9929 - auc: 0.9969 - val_loss: 0.3613 - val_accuracy: 0.9450 - val_auc: 0.9985 - lr: 9.9901e-04
Epoch 103/300
31/31 [==============================] - 1s 42ms/step - loss: 0.3133 - accuracy: 0.9817 - auc: 0.9948 - val_loss: 0.3392 - val_accuracy: 0.9633 - val_auc: 0.9983 - lr: 9.9606e-04
Epoch 104/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3127 - accuracy: 0.9807 - auc: 0.9955 - val_loss: 0.3776 - val_accuracy: 0.9541 - val_auc: 0.9934 - lr: 9.9114e-04
Epoch 105/300
31/31 [==============================] - 1s 43ms/step - loss: 0.3096 - accuracy: 0.9827 - auc: 0.9950 - val_loss: 0.5150 - val_accuracy: 0.9083 - val_auc: 0.9893 - lr: 9.8429e-04
Epoch 106/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3095 - accuracy: 0.9827 - auc: 0.9940 - val_loss: 0.3514 - val_accuracy: 0.9633 - val_auc: 0.9973 - lr: 9.7553e-04
Epoch 107/300
31/31 [==============================] - 1s 44ms/step - loss: 0.3020 - accuracy: 0.9827 - auc: 0.9967 - val_loss: 0.3992 - val_accuracy: 0.9450 - val_auc: 0.9953 - lr: 9.6489e-04
Epoch 108/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2930 - accuracy: 0.9898 - auc: 0.9971 - val_loss: 0.3185 - val_accuracy: 0.9725 - val_auc: 0.9973 - lr: 9.5242e-04
Epoch 109/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2840 - accuracy: 0.9939 - auc: 0.9984 - val_loss: 0.3123 - val_accuracy: 0.9725 - val_auc: 0.9978 - lr: 9.3816e-04
Epoch 110/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2947 - accuracy: 0.9827 - auc: 0.9975 - val_loss: 0.3297 - val_accuracy: 0.9633 - val_auc: 0.9980 - lr: 9.2217e-04
Epoch 111/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2902 - accuracy: 0.9908 - auc: 0.9956 - val_loss: 0.3313 - val_accuracy: 0.9725 - val_auc: 0.9971 - lr: 9.0452e-04
Epoch 112/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2745 - accuracy: 0.9929 - auc: 0.9994 - val_loss: 0.3480 - val_accuracy: 0.9541 - val_auc: 0.9983 - lr: 8.8527e-04
Epoch 113/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2868 - accuracy: 0.9868 - auc: 0.9983 - val_loss: 0.2851 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 8.6450e-04
Epoch 114/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2963 - accuracy: 0.9847 - auc: 0.9957 - val_loss: 0.3107 - val_accuracy: 0.9633 - val_auc: 0.9997 - lr: 8.4229e-04
Epoch 115/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2676 - accuracy: 0.9959 - auc: 0.9989 - val_loss: 0.3130 - val_accuracy: 0.9725 - val_auc: 0.9988 - lr: 8.1873e-04
Epoch 116/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2837 - accuracy: 0.9878 - auc: 0.9962 - val_loss: 0.2988 - val_accuracy: 0.9725 - val_auc: 0.9993 - lr: 7.9391e-04
Epoch 117/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2761 - accuracy: 0.9908 - auc: 0.9984 - val_loss: 0.2797 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 7.6794e-04
Epoch 118/300
31/31 [==============================] - 1s 46ms/step - loss: 0.2752 - accuracy: 0.9908 - auc: 0.9974 - val_loss: 0.3361 - val_accuracy: 0.9633 - val_auc: 0.9993 - lr: 7.4090e-04
Epoch 119/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2693 - accuracy: 0.9929 - auc: 0.9986 - val_loss: 0.3585 - val_accuracy: 0.9450 - val_auc: 0.9973 - lr: 7.1292e-04
Epoch 120/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2664 - accuracy: 0.9929 - auc: 0.9993 - val_loss: 0.3084 - val_accuracy: 0.9633 - val_auc: 0.9993 - lr: 6.8409e-04
Epoch 121/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2745 - accuracy: 0.9908 - auc: 0.9968 - val_loss: 0.3107 - val_accuracy: 0.9633 - val_auc: 0.9990 - lr: 6.5454e-04
Epoch 122/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2659 - accuracy: 0.9949 - auc: 0.9989 - val_loss: 0.2833 - val_accuracy: 0.9725 - val_auc: 0.9998 - lr: 6.2438e-04
Epoch 123/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2578 - accuracy: 0.9959 - auc: 0.9989 - val_loss: 0.2839 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 5.9373e-04
Epoch 124/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2580 - accuracy: 0.9980 - auc: 0.9987 - val_loss: 0.2915 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 5.6271e-04
Epoch 125/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2551 - accuracy: 0.9959 - auc: 0.9995 - val_loss: 0.2709 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 5.3144e-04
Epoch 126/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2549 - accuracy: 0.9980 - auc: 0.9999 - val_loss: 0.2896 - val_accuracy: 0.9633 - val_auc: 0.9995 - lr: 5.0005e-04
Epoch 127/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2572 - accuracy: 0.9949 - auc: 0.9993 - val_loss: 0.2894 - val_accuracy: 0.9633 - val_auc: 0.9993 - lr: 4.6866e-04
Epoch 128/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2565 - accuracy: 0.9959 - auc: 0.9991 - val_loss: 0.2832 - val_accuracy: 0.9633 - val_auc: 0.9998 - lr: 4.3739e-04
Epoch 129/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2480 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2723 - val_accuracy: 0.9817 - val_auc: 0.9997 - lr: 4.0637e-04
Epoch 130/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2560 - accuracy: 0.9959 - auc: 0.9984 - val_loss: 0.2598 - val_accuracy: 0.9908 - val_auc: 0.9998 - lr: 3.7572e-04
Epoch 131/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2466 - accuracy: 0.9990 - auc: 0.9999 - val_loss: 0.2583 - val_accuracy: 0.9908 - val_auc: 0.9995 - lr: 3.4556e-04
Epoch 132/300
31/31 [==============================] - ETA: 0s - loss: 0.2601 - accuracy: 0.9908 - auc: 0.9984
Epoch 132: AUC improved from 0.9998 to 1.0000 at same accuracy 0.9908, saving model to models/ALL_fold10_best.h5
31/31 [==============================] - 1s 48ms/step - loss: 0.2601 - accuracy: 0.9908 - auc: 0.9984 - val_loss: 0.2597 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 3.1601e-04
Epoch 133/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2446 - accuracy: 1.0000 - auc: 1.0000 - val_loss: 0.2677 - val_accuracy: 0.9817 - val_auc: 0.9998 - lr: 2.8718e-04
Epoch 134/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2526 - accuracy: 0.9949 - auc: 0.9998 - val_loss: 0.2626 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 2.5920e-04
Epoch 135/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2465 - accuracy: 0.9980 - auc: 0.9998 - val_loss: 0.2595 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 2.3216e-04
Epoch 136/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2431 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2577 - val_accuracy: 0.9908 - val_auc: 0.9998 - lr: 2.0619e-04
Epoch 137/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2426 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2576 - val_accuracy: 0.9908 - val_auc: 0.9998 - lr: 1.8137e-04
Epoch 138/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2464 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2560 - val_accuracy: 0.9908 - val_auc: 0.9998 - lr: 1.5781e-04
Epoch 139/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2474 - accuracy: 0.9980 - auc: 0.9987 - val_loss: 0.2541 - val_accuracy: 0.9908 - val_auc: 0.9997 - lr: 1.3560e-04
Epoch 140/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2460 - accuracy: 0.9980 - auc: 0.9991 - val_loss: 0.2536 - val_accuracy: 0.9908 - val_auc: 0.9998 - lr: 1.1483e-04
Epoch 141/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2425 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2534 - val_accuracy: 0.9908 - val_auc: 0.9998 - lr: 9.5582e-05
Epoch 142/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2453 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2541 - val_accuracy: 0.9908 - val_auc: 0.9998 - lr: 7.7928e-05
Epoch 143/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2442 - accuracy: 0.9990 - auc: 0.9995 - val_loss: 0.2554 - val_accuracy: 0.9908 - val_auc: 1.0000 - lr: 6.1940e-05
Epoch 144/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2424 - accuracy: 0.9980 - auc: 1.0000 - val_loss: 0.2586 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 4.7682e-05
Epoch 145/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2400 - accuracy: 1.0000 - auc: 1.0000 - val_loss: 0.2592 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 3.5208e-05
Epoch 146/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2420 - accuracy: 0.9990 - auc: 1.0000 - val_loss: 0.2595 - val_accuracy: 0.9817 - val_auc: 0.9998 - lr: 2.4569e-05
Epoch 147/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2442 - accuracy: 0.9980 - auc: 0.9998 - val_loss: 0.2598 - val_accuracy: 0.9817 - val_auc: 0.9998 - lr: 1.5807e-05
Epoch 148/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2397 - accuracy: 1.0000 - auc: 1.0000 - val_loss: 0.2589 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 8.9555e-06
Epoch 149/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2434 - accuracy: 0.9980 - auc: 0.9995 - val_loss: 0.2585 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 4.0423e-06
Epoch 150/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2426 - accuracy: 0.9990 - auc: 0.9997 - val_loss: 0.2585 - val_accuracy: 0.9817 - val_auc: 1.0000 - lr: 1.0865e-06
Epoch 151/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2445 - accuracy: 0.9980 - auc: 0.9988 - val_loss: 0.2677 - val_accuracy: 0.9725 - val_auc: 1.0000 - lr: 0.0010
Epoch 152/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2494 - accuracy: 0.9939 - auc: 0.9992 - val_loss: 0.3629 - val_accuracy: 0.9541 - val_auc: 0.9995 - lr: 9.9901e-04
Epoch 153/300
31/31 [==============================] - 1s 42ms/step - loss: 0.2580 - accuracy: 0.9888 - auc: 0.9973 - val_loss: 0.4208 - val_accuracy: 0.9266 - val_auc: 0.9988 - lr: 9.9606e-04
Epoch 154/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2632 - accuracy: 0.9868 - auc: 0.9964 - val_loss: 0.3999 - val_accuracy: 0.9358 - val_auc: 0.9961 - lr: 9.9114e-04
Epoch 155/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2492 - accuracy: 0.9919 - auc: 0.9992 - val_loss: 0.3144 - val_accuracy: 0.9633 - val_auc: 0.9947 - lr: 9.8429e-04
Epoch 156/300
31/31 [==============================] - 1s 41ms/step - loss: 0.2605 - accuracy: 0.9868 - auc: 0.9953 - val_loss: 0.2559 - val_accuracy: 0.9817 - val_auc: 0.9995 - lr: 9.7553e-04
Epoch 157/300
31/31 [==============================] - 1s 44ms/step - loss: 0.2559 - accuracy: 0.9929 - auc: 0.9952 - val_loss: 0.3152 - val_accuracy: 0.9541 - val_auc: 0.9937 - lr: 9.6489e-04
Epoch 158/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2681 - accuracy: 0.9807 - auc: 0.9962 - val_loss: 0.4054 - val_accuracy: 0.9266 - val_auc: 0.9954 - lr: 9.5242e-04
Epoch 159/300
31/31 [==============================] - 1s 43ms/step - loss: 0.2492 - accuracy: 0.9888 - auc: 0.9987 - val_loss: 0.3921 - val_accuracy: 0.9358 - val_auc: 0.9914 - lr: 9.3816e-04
Epoch 160/300
31/31 [==============================] - 1s 45ms/step - loss: 0.2655 - accuracy: 0.9827 - auc: 0.9970 - val_loss: 0.2853 - val_accuracy: 0.9633 - val_auc: 0.9964 - lr: 9.2217e-04
Epoch 161/300
30/31 [============================>.] - ETA: 0s - loss: 0.2549 - accuracy: 0.9917 - auc: 0.9974
Epoch 161: ReduceLROnPlateau reducing learning rate to 0.0004522590315900743.
31/31 [==============================] - 1s 45ms/step - loss: 0.2550 - accuracy: 0.9908 - auc: 0.9974 - val_loss: 0.2611 - val_accuracy: 0.9633 - val_auc: 1.0000 - lr: 9.0452e-04
Epoch 161: early stopping

Restoring best model from epoch 132 with accuracy 0.9908 and AUC 1.0000

--- Fold 10 Results (threshold=0.5) ---
**ACCURACY: 0.9908**
AUC: 1.0000
Sensitivity (Recall): 0.9831
Precision: 1.0000
F1-Score: 0.9915
Specificity: 1.0000

============================================================
CROSS-VALIDATION SUMMARY
============================================================

**BEST FOLD: Fold 1 with accuracy 1.0000 and AUC 1.0000**

Metrics Summary (all at threshold=0.5):
  **ACCURACY: 0.9963 ± 0.0045 (min: 0.9908, max: 1.0000)**
  AUC: 1.0000 ± 0.0000 (min: 1.0000, max: 1.0000)
  SENSITIVITY: 0.9949 ± 0.0078 (min: 0.9828, max: 1.0000)
  SPECIFICITY: 0.9980 ± 0.0060 (min: 0.9800, max: 1.0000)
  PRECISION: 0.9983 ± 0.0050 (min: 0.9833, max: 1.0000)
  F1: 0.9966 ± 0.0042 (min: 0.9913, max: 1.0000)

Perfect accuracy folds: 6/10

Per-Fold Results:
  Fold 1: Accuracy=1.0000, AUC=1.0000 <- BEST
  Fold 2: Accuracy=1.0000, AUC=1.0000
  Fold 3: Accuracy=0.9908, AUC=1.0000
  Fold 4: Accuracy=1.0000, AUC=1.0000
  Fold 5: Accuracy=1.0000, AUC=1.0000
  Fold 6: Accuracy=1.0000, AUC=1.0000
  Fold 7: Accuracy=1.0000, AUC=1.0000
  Fold 8: Accuracy=0.9908, AUC=1.0000
  Fold 9: Accuracy=0.9908, AUC=1.0000
  Fold 10: Accuracy=0.9908, AUC=1.0000

============================================================
OPTIMAL THRESHOLD ANALYSIS (for reference only)
============================================================
Optimization metric: accuracy

Cross-validation optimal thresholds:
  Fold 1: 0.080
  Fold 2: 0.180
  Fold 3: 0.170
  Fold 4: 0.230
  Fold 5: 0.220
  Fold 6: 0.420
  Fold 7: 0.170
  Fold 8: 0.810
  Fold 9: 0.050
  Fold 10: 0.050

Mean CV optimal threshold: 0.238 ± 0.217
Threshold range: [0.050, 0.810]

Note: All reported metrics above use the fixed threshold of 0.5

Threshold info saved to features/'ALL_thresholds.npz'

============================================================
FINAL SUMMARY - CROSS-VALIDATION RESULTS
============================================================
**Best CV Fold: 1 (Accuracy=1.0000, AUC=1.0000)**
Mean CV Accuracy: 0.9963 ± 0.0045
Mean CV AUC: 1.0000 ± 0.0000
Perfect accuracy folds: 6/10
All metrics reported at threshold: 0.5
============================================================

Completed at: 2025-08-09 08:21:31
Log file saved to: classifier-All_LOG.txt
============================================================

Process finished with exit code 0
