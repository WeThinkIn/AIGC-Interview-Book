# 2460. 对数组执行操作

[力扣中国站原题](https://leetcode.cn/problems/apply-operations-to-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

从左向右依次将相邻相等的值合并到左侧并把右侧变零，最后把所有零移到末尾。

## 按原顺序合并相邻项，同时压紧非零值

处理完当前位置和右邻居的合并后，当前位置不会再参与以后的操作。如果它非零就写到最早空位，扫描完后把剩余后缀补零。

## 为什么成立

写指针始终不超过当前读指针，已确定的值往左移动不会改变尚未判定的相邻对。非零元素按读入顺序写入，最终补零恰好等价于稳定移动全部零。

## Python 3 实现

```python
class Solution:
    def applyOperations(self, nums):
        n = len(nums)
        write = 0
        for i in range(n):
            if i + 1 < n and nums[i] == nums[i + 1]:
                nums[i] *= 2
                nums[i + 1] = 0
            if nums[i]:
                nums[write] = nums[i]
                write += 1
        for j in range(write, n):
            nums[j] = 0
        return nums
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

合并后的右项要在下一轮以零参与比较。原地写入会改变传入数组。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
