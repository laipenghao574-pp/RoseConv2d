import torch

import torch.nn as nn

import torch.nn.functional as F



class TriangleConv2d(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=2, dilation=1, bias=True):

        super(TriangleConv2d, self).__init__()

        self.kernel_size = kernel_size

        self.out_channels = out_channels

        self.stride = stride

        self.padding = padding

        self.dilation = dilation

        self.bias = bias



        # 定义四个三角形卷积核

        self.left_top_triangle = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))

        self.right_top_triangle = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))

        self.right_bottom_triangle = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))

        self.left_bottom_triangle = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))



        # 初始化卷积核为三角形形状

        self._initialize_triangle_kernels()



        if self.bias:

            self.bias_param = nn.Parameter(torch.randn(out_channels))

        else:

            self.register_parameter('bias_param', None)



    def _initialize_triangle_kernels(self):

        # 初始化为三角形形状

        for i in range(self.kernel_size):

            for j in range(self.kernel_size):

                if i + j >= self.kernel_size:  # 左上三角

                    self.left_top_triangle.data[:, :, i, j] = 0

                if i < j:  # 左下三角

                    self.left_bottom_triangle.data[:, :, i, j] = 0

                if i + j < self.kernel_size - 1:  # 右下三角

                    self.right_bottom_triangle.data[:, :, i, j] = 0

                if i > j:  # 右上三角的左下部分

                    self.right_top_triangle.data[:, :, i, j] = 0



    def forward(self, x):

        # 分别进行四个三角形卷积

        left_top = F.conv2d(x, self.left_top_triangle, stride=self.stride, padding=self.padding, dilation=self.dilation)

        right_top = F.conv2d(x, self.right_top_triangle, stride=self.stride, padding=self.padding, dilation=self.dilation)

        right_bottom = F.conv2d(x, self.right_bottom_triangle, stride=self.stride, padding=self.padding, dilation=self.dilation)

        left_bottom = F.conv2d(x, self.left_bottom_triangle, stride=self.stride, padding=self.padding, dilation=self.dilation)



        # 将四个卷积结果相加

        output = left_top + right_top + right_bottom + left_bottom



        if self.bias:

            output = output + self.bias_param.view(1, -1, 1, 1)



        return output



#     def print_kernels(self):

#         # 打印卷积核矩阵

#         print("Left Top Triangle Kernel:\n", self.left_top_triangle[0, 0].detach().numpy())

#         print("Right Top Triangle Kernel:\n", self.right_top_triangle[0, 0].detach().numpy())

#         print("Left Bottom Triangle Kernel:\n", self.left_bottom_triangle[0, 0].detach().numpy())

#         print("Right Bottom Triangle Kernel:\n", self.right_bottom_triangle[0, 0].detach().numpy())

#

# # 可视化卷积核

# if __name__ == "__main__":

#     triangle_conv = TriangleConv2d(in_channels=1, out_channels=1, kernel_size=5)

#     triangle_conv.print_kernels()
