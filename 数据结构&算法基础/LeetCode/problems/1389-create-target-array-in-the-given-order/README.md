# 1389. 按既定顺序创建目标数组

[力扣中国站原题](https://leetcode.cn/problems/create-target-array-in-the-given-order/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

按给定顺序把各元素插入指定下标，返回全部插入后的数组。

## 逆序操作并在树状数组中选择空位

逆序处理插入记录。树状数组维护最终数组中还没有被占用的位置数，并用倍增找到从零开始的第 k 个空位。

## 为什么成立

撤去所有更晚的插入后，剩余相对次序同当时的数组完全相同。当前插入下标在这些槽位中就是最终位置，写入后再从空位集合删除。

## Python 3 实现

```python
class Solution:
    def createTargetArray(self, nums, index):
        n = len(nums)
        tree = [i & -i for i in range(n + 1)]
        out = [0] * n
        for x, k in zip(reversed(nums), reversed(index)):
            pos = 0
            step = 1 << (n.bit_length() - 1)
            while step:
                nxt = pos + step
                if nxt <= n and tree[nxt] <= k:
                    k -= tree[nxt]
                    pos = nxt
                step >>= 1
            out[pos] = x
            j = pos + 1
            while j <= n:
                tree[j] -= 1
                j += j & -j
        return out
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

查询使用零基序号，内部更新使用一基下标。插在开头和插在当时末尾都可以统一处理。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
