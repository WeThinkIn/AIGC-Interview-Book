# 1566. 重复至少 K 次且长度为 M 的模式

[力扣中国站原题](https://leetcode.cn/problems/detect-pattern-of-length-m-repeated-k-or-more-times/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

判断是否存在一个长度 m 的片段紧接着重复至少 k 次。

## 寻找连续相隔 m 位相等的位置

把每个位置与它前方 m 位比较，统计连续相等的次数。达到 (k−1)m 时即可确认。

## 为什么成立

除第一段外，每一段的所有元素都应与上一段对应位置相同。连续 (k−1)m 个这样的比较成立，既必要也充分。

## Python 3 实现

```python
class Solution:
    def containsPattern(self, arr, m, k):
        need = (k - 1) * m
        run = 0
        for i in range(m, len(arr)):
            if arr[i] == arr[i - m]:
                run += 1
                if run == need:
                    return True
            else:
                run = 0
        return False
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

题目规定 k 至少为二。长度不足 mk 时计数自然无法达到阈值。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
