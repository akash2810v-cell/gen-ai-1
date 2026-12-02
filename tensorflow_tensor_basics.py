"""Introductory examples of TensorFlow tensor operations.

Install dependencies with: python -m pip install tensorflow numpy
"""

import numpy as np
import tensorflow as tf


def main():
    print("TensorFlow Version:", tf.__version__)

    # 1. Create tensors with different ranks and data types.
    scalar = tf.constant(5)
    vector = tf.constant([1, 2, 3, 4])
    matrix = tf.constant([[1, 2], [3, 4]])
    float_vector = tf.constant([1, 2, 3], dtype=tf.float32)

    print("Scalar:", scalar)
    print("Vector:", vector)
    print("Matrix:", matrix)
    print("Float vector:", float_vector)

    # 2. Inspect tensor attributes.
    sample = tf.constant([[10, 20], [30, 40]])
    print("Shape:", sample.shape)
    print("Data type:", sample.dtype)
    print("Rank:", tf.rank(sample).numpy())

    # 3. Basic element-wise arithmetic.
    left = tf.constant([2, 4, 6])
    right = tf.constant([1, 3, 5])
    print("Addition:", tf.add(left, right))
    print("Subtraction:", tf.subtract(left, right))
    print("Multiplication:", tf.multiply(left, right))
    print("Division:", tf.divide(left, right))

    # 4. Matrix operations.
    first_matrix = tf.constant([[1, 2], [3, 4]])
    second_matrix = tf.constant([[5, 6], [7, 8]])
    print("Matrix multiplication:\n", tf.matmul(first_matrix, second_matrix))
    print("Transpose:\n", tf.transpose(first_matrix))

    # 5. Reshape a tensor without changing its number of elements.
    values = tf.constant([1, 2, 3, 4, 5, 6])
    print("Reshaped tensor:\n", tf.reshape(values, (2, 3)))

    # 6. Convert between NumPy arrays and TensorFlow tensors.
    numpy_array = np.array([10, 20, 30])
    tensor = tf.convert_to_tensor(numpy_array)
    print("Tensor from NumPy:", tensor)
    print("NumPy array from tensor:", tensor.numpy())

    # 7. Create and update a TensorFlow variable.
    variable = tf.Variable([1.0, 2.0, 3.0])
    print("Initial variable:", variable)
    variable.assign([4.0, 5.0, 6.0])
    print("Updated variable:", variable)

    # 8. Define a simple function that TensorFlow can trace and optimize.
    @tf.function
    def tensor_add(x, y):
        return x + y

    print("tf.function addition:", tensor_add(tf.constant(10), tf.constant(20)))


if __name__ == "__main__":
    main()
