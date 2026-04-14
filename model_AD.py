import tensorflow as tf
import pandas as pd
from tensorflow.keras import layers


num=5
def prepare_data():
    data = pd.read_excel('path', header=None,engine='openpyxl').values
    label = pd.read_excel('path', header=None,engine='openpyxl').values
    data = data.reshape(data.shape[0],3,90)
    return data,label # data (N,3,90)；label (N,)
class Attention(tf.keras.Model):
    def __init__(self):
        super(Attention,self).__init__()
        self.fc1 = layers.Dense(3//2,activation='relu',kernel_regularizer=tf.keras.regularizers.l2(0.01))
        self.fc2 = layers.Dense(3,activation='softmax',kernel_regularizer=tf.keras.regularizers.l2(0.01))
    def call_sample_channel(self,x):
        h1 = tf.reduce_mean(x, axis=2, keepdims=False)
        h1 = self.fc1(h1)
        h1 = self.fc2(h1)
        weights = tf.expand_dims(h1, axis=2)
        output = x * weights
        output = output + x
        return output,weights
    def call_channel(self,x):
        h1 = tf.reduce_mean(x, axis=2, keepdims=False)
        h1 = tf.reduce_mean(h1, axis=0, keepdims=True)
        h1 = self.fc1(h1)
        h1 = self.fc2(h1)
        weights = tf.expand_dims(h1, axis=2)
        output = x * weights
        output = output + x
        return output,weights

class Fusion(tf.keras.Model):
    def __init__(self):
        super(Fusion,self).__init__()
        self.conv = tf.keras.layers.Conv1D(
            filters=1,
            kernel_size=3,
            padding='same',
            activation=None,
            kernel_regularizer=tf.keras.regularizers.l2(0.01),
            use_bias=True)
        self.bn = tf.keras.layers.BatchNormalization()
        self.relu = tf.keras.layers.ReLU()
    def call(self,x):
        x = tf.transpose(x, perm=[0, 2, 1])
        h1 = self.conv(x)
        h1 = self.relu(h1)
        h1 = tf.transpose(h1, perm=[0, 2, 1])
        return h1


class Encoder(tf.keras.Model):
    def __init__(self):
        super(Encoder, self).__init__()
        self.fc0 = layers.Flatten()
        self.fc1 = layers.Dense(240, kernel_initializer='he_normal', activation='relu')
        self.fc2 = layers.Dense(160, kernel_initializer='he_normal',activation='relu')
        self.fc3_mu = layers.Dense(num * 20)
        self.fc3_logvar = layers.Dense(num * 20)
    def call(self, x):
        h1 = self.fc0(x)
        h1 = self.fc1(h1)
        h1 = self.fc2(h1)
        mu = self.fc3_mu(h1)
        logvar = self.fc3_logvar(h1)
        mu = tf.reshape(mu, (-1, num, 20))
        logvar = tf.reshape(logvar, (-1, num, 20))
        return h1, mu, logvar

class Decoder(tf.keras.Model):
    def __init__(self):
        super(Decoder, self).__init__()
        self.fc1 = layers.Dense(80, kernel_initializer='he_normal',activation='relu')
        self.fc2 = layers.Dense(180, kernel_initializer='he_normal',activation='relu')
        self.fc3 = layers.Dense(270)
        self.relu2 = tf.keras.layers.LeakyReLU(alpha=-1)
    def call(self, z):
        h1 = self.fc1(z)
        h1 = self.fc2(h1)
        h1 = self.fc3(h1)
        h1 = self.relu2(h1)
        return h1

# 定义分类器
def residual_block(filters, apply_dropout=True):

    result = tf.keras.Sequential()
    result.add(tf.keras.layers.Dense(filters, kernel_initializer='he_normal',
                                     kernel_regularizer=tf.keras.regularizers.l2(0.01)))
    result.add(tf.keras.layers.BatchNormalization())
    if apply_dropout:
        result.add(tf.keras.layers.Dropout(0.2))
    result.add(tf.keras.layers.ReLU())

    result.add(tf.keras.layers.Dense(filters, kernel_initializer='he_normal',
                                     kernel_regularizer=tf.keras.regularizers.l2(0.01)))
    result.add(tf.keras.layers.BatchNormalization())
    if apply_dropout:
        result.add(tf.keras.layers.Dropout(0.2))
    result.add(tf.keras.layers.ReLU())
    return result
class Classifier_resblock(tf.keras.Model):
    def __init__(self):
        super(Classifier_resblock,self).__init__()
        self.fc1 = layers.Dense(10,kernel_initializer='he_normal',activation='relu')
        self.block_stack_1 = residual_block(10, apply_dropout=False)
        self.block_stack_2 = residual_block(10, apply_dropout=False)
        self.fc3 = layers.Dense(num,activation='softmax')

    def call(self,h1):
        h1 = self.fc1(h1)
        h_ = h1
        h2 = self.block_stack_1(h1)
        h1 = h2 + h1
        h3 = self.block_stack_2(h1)
        h1 = h3 + h1
        h1 = h_ + h1
        y_out = self.fc3(h1)
        return y_out


class VAE_AD_biotype(tf.keras.Model):
    def __init__(self):
        super(VAE_AD_biotype,self).__init__()
        self.attention = Attention()
        self.fusion = Fusion()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.classifier_resblock = Classifier_resblock()

    def reparameterize(self,mu,logvar):
        std = tf.exp(0.5 * logvar)
        eps = tf.random.normal(shape=tf.shape(std))
        return mu + eps * std

    def forward_1(self,data,flag,mu_ave,label,mean_hc,num_cluster):
        x1,channel_att_weight = self.attention.call_channel(data)
        x2 = self.fusion.call(x1)
        x = tf.concat([x1, x2], axis=1)
        x = layers.BatchNormalization()(x)

        h1, mu, logvar = self.encoder.call(x)
        mu_HC = mu[:,0:1,:]
        mu_HC = tf.boolean_mask(mu_HC, label.ravel()==0,axis=0)
        mu_AD = mu[:,1:num_cluster,:]
        mu_AD = tf.boolean_mask(mu_AD, label.ravel()>0,axis=0)

        if flag == 1:
            distances = tf.norm( mu_AD - tf.reduce_mean(mu_AD,axis=0,keepdims=True),axis=2)#(n2,2)
        else:
            tmp_ = mu_ave[1:num_cluster]
            tmp_ = tf.expand_dims(tmp_, axis=0)
            distances = tf.norm(mu_AD - tmp_, axis=2)


        closest_index = tf.argmin(distances,axis=1)
        closest_idx_all = tf.zeros([data.shape[0],], dtype=tf.int64)

        indices = tf.reshape(tf.where(label.ravel() > 0),[-1])
        closest_idx_all = tf.tensor_scatter_nd_update(closest_idx_all, tf.reshape(indices, (-1, 1)), closest_index+1)



        if flag == 1:
            closest_idx_all = label.ravel()

        mu_ave_ = tf.zeros([num_cluster, 20], dtype=tf.float32)
        for i in range (num_cluster):
            mask = tf.equal(closest_idx_all, i)
            class_sample = tf.boolean_mask(mu, mask,axis=0)
            test = class_sample[:,i:i+1,:]
            mu_ave_ = \
                tf.tensor_scatter_nd_update(mu_ave_, indices=tf.constant([[i]]), updates=tf.reduce_mean(test, axis=0))

        if flag == 1:
            mu_ave = mu_ave_
        else:
            mu_ave = mu_ave_

        mu = tf.gather(mu, tf.cast(closest_idx_all, dtype=tf.int64), axis=1, batch_dims=1)
        logvar = tf.gather(logvar, tf.cast(closest_idx_all, dtype=tf.int64), axis=1, batch_dims=1)
        z = self.reparameterize(mu, logvar)
        reconstructed_x = self.decoder.call(z)
        reconstructed_x = tf.reshape(reconstructed_x, (-1, 3, 90))
        class_output = self.classifier_resblock.call(z)
        return reconstructed_x, mu, logvar, class_output, closest_idx_all, mu_ave,z,channel_att_weight



def loss_function_2(reconstructed_data,data,label,class_output,mu,logvar):
    loss_mse = tf.keras.losses.MeanSquaredError()(reconstructed_data, data)
    loss_kld = -0.5 * tf.reduce_sum(1 + logvar - tf.square(mu) - tf.exp(logvar))
    loss_ce = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)(label, class_output)
    return loss_mse, tf.cast(loss_kld, tf.float64),tf.cast(loss_ce, tf.float64)

def loss_function_diff(mu_ave):
    mu_ave_ = mu_ave-mu_ave[0]
    mu_ave_ = mu_ave_[1:]
    energy_ =tf.norm(mu_ave_, ord=2, axis=1, keepdims=True)
    mu_ave_En = mu_ave_/energy_
    tmp_ = tf.matmul(mu_ave_En,mu_ave_En,transpose_b=True)
    MU = tf.reduce_sum(tf.abs(tmp_)) - tf.reduce_sum(tf.linalg.diag_part(tmp_))
    MU_dif_mse = tf.keras.losses.MeanSquaredError()(mu_ave_, tf.zeros([mu_ave_.shape[0], mu_ave_.shape[1]], dtype=tf.float32) )

    return tf.cast(MU, tf.float64),tf.cast(MU_dif_mse, tf.float64)




