
import numpy as np
import tensorflow as tf
from model_AD import VAE_AD_biotype,prepare_data,loss_function_2,loss_function_diff


if __name__ == '__main__':
    K_list = []
    CHI_list = []
    SI_list = []
    K_num= 50
    num_epochs = 400


    for K in range(K_num):
        num_cluster = 5 # biotypes + HC
        data,label = prepare_data()
        source_data = data
        source_label = label

        y_out_test_list = []
        label_test_list = []


        Model_AD = VAE_AD_biotype()
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)


        mean_HC = np.mean(source_data[source_label.ravel() == 0], axis=0, keepdims=True)


        for epoch in range(num_epochs):
            Flag = 0
            if epoch == 0:
                Flag = 1
                mu_ave = tf.zeros([num_cluster, 20], dtype=tf.float32)#初始

            with tf.GradientTape() as tape:
                reconstructed_x, mu, logvar, class_output, closest_idx_all, mu_ave,z,att_weight \
                    = Model_AD.forward_1(data=source_data, flag=Flag, mu_ave=mu_ave, label=source_label,mean_hc=mean_HC,num_cluster=num_cluster)

                MSE, KLD, CE =loss_function_2(reconstructed_data=reconstructed_x,
                                    data=source_data,
                                    label=closest_idx_all,
                                    class_output=class_output,
                                    mu=mu,
                                    logvar=logvar)
                MU, _ = loss_function_diff(mu_ave)
                reconstructed_mu_ave = Model_AD.decoder.call(mu_ave)
                Recon_MU,Recon_MU_mse = loss_function_diff(reconstructed_mu_ave)


                loss_total = 100 * MSE + 1*KLD + 10000*CE + 10000*MU + 1 * Recon_MU - 1 * Recon_MU_mse


            grads = tape.gradient(loss_total, Model_AD.trainable_variables)
            optimizer.apply_gradients(zip(grads, Model_AD.trainable_variables))

            print(f'K:{K+1}--{epoch + 1}/{num_epochs},MSE:{MSE},CE:{CE},MU:{MU},Recon_MU:{Recon_MU},Recon_MU_mse:{Recon_MU_mse}')






