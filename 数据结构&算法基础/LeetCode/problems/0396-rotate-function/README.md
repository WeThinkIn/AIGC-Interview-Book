# 396. 旋转函数

[力扣中国站原题](https://leetcode.cn/problems/rotate-function/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/rotate-function/submissions/764047514/)已核对 59/59 个用例。运行时间 114 ms，击败 **99.21%**，内存 30.6 MB，击败 63.78%。 [查看同语言对比](../../官方判题.md)

数组循环右移不同次数后，以各下标为权计算总和，求其最大值。

## 从相邻右移的差值更新加权和

先求未旋转的加权和与元素总和。每次右移将加权和加上总和，再减去 n 倍本次移到首位的元素。

## 为什么成立

普通元素的下标都增加一，末元素则从 n−1 变成零。若先给所有元素加一倍贡献，末元素会比真实结果多计 n 倍，减去即可。

## Python 3 实现

```python
class Solution:
    def maxRotateFunction(self, nums):
        n = len(nums)
        total = sum(nums)
        cur = sum(i * x for i, x in enumerate(nums))
        best = cur
        for i in range(n - 1, 0, -1):
            cur += total - n * nums[i]
            if cur > best:
                best = cur
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

初始排列也参与比较。右移时依次回到首位的是原数组从尾向前的元素。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
