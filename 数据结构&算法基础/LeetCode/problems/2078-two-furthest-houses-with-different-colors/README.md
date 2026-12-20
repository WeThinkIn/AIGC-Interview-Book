# 2078. 两栋颜色不同且距离最远的房子

[力扣中国站原题](https://leetcode.cn/problems/two-furthest-houses-with-different-colors/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

求两座颜色不同的房子之间最大的下标差。

## 只比较包含首端或末端的异色配对

从左找第一座与末座颜色不同的房子，再从右找最后一座与首座颜色不同的房子，两种跨度取较大值。

## 为什么成立

任意异色对若右端与首座异色，可把左端移到开头。若同色，原左端已与首座异色，也可让它与末座配对或让末座与首座配对，至少一种端点方案不会更短。

## Python 3 实现

```python
class Solution:
    def maxDistance(self, colors):
        n = len(colors)
        i = 0
        while colors[i] == colors[-1]:
            i += 1
        j = n - 1
        while colors[j] == colors[0]:
            j -= 1
        return max(j, n - 1 - i)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

题目保证至少存在两种颜色，因此两个扫描都会在边界内结束。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
