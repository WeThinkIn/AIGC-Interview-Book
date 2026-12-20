# 1646. 获取生成数组中的最大值

[力扣中国站原题](https://leetcode.cn/problems/get-maximum-in-generated-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

按偶数位复制、奇数位相加的递推定义生成数组，求从零到 n 的最大值。

## 按依赖顺序构造生成数组

从初始两项向后追加。偶数位取一半下标的值，奇数位再加相邻下一项，最后取全数组最大值。

## 为什么成立

从下标二开始，实际读取的依赖下标都严格更小。按递增顺序填入后，每项都满足定义。

## Python 3 实现

```python
class Solution:
    def getMaximumGenerated(self, n):
        if not n:
            return 0
        a = [0, 1]
        for i in range(2, n + 1):
            j = i // 2
            a.append(a[j] + (a[j + 1] if i % 2 else 0))
        return max(a)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

n 为零时答案仅取初始第零项。最后一个下标也要参与最大值比较。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
