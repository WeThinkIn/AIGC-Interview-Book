# 1437. 是否所有 1 都至少相隔 k 个元素

[力扣中国站原题](https://leetcode.cn/problems/check-if-all-1s-are-at-least-length-k-places-away/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

判断二进制数组中任意两个一之间是否至少隔着 k 个位置。

## 只核对相邻两个一之间的距离

只记录上一个一的下标，发现下一个一时比较两者下标之差是否至少为 k+1。

## 为什么成立

任何非相邻的一之间的距离只会更大。因此所有相邻对满足限制就能保证所有对满足限制。

## Python 3 实现

```python
class Solution:
    def kLengthApart(self, nums, k):
        last = -k - 1
        for i, x in enumerate(nums):
            if x:
                if i - last <= k:
                    return False
                last = i
        return True
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

不足两个一时条件自然成立。k 为零时相邻的两个一也允许。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
