# 1521. 找到最接近目标值的函数值

[力扣中国站原题](https://leetcode.cn/problems/find-a-value-of-a-mysterious-function-closest-to-target/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

在所有非空子数组的按位与结果中，求离目标值最近的绝对差。

## 压缩相同右端点的不同按位与结果

维护以上一个位置结尾的所有不同结果，分别与新数按位与，再补入单元素区间。

## 为什么成立

固定右端点逐步向左扩展时，每次结果改变都会清掉至少一个原本为一的位，清掉的位无法恢复。因此最多有 B+1 个不同状态，合并相同状态不会影响后续转移。

## Python 3 实现

```python
class Solution:
    def closestToTarget(self, arr, target):
        values = set()
        best = abs(arr[0] - target)
        for x in arr:
            values = {x & v for v in values}
            values.add(x)
            for v in values:
                diff = abs(v - target)
                if diff < best:
                    best = diff
                    if not diff:
                        return 0
        return best
```

时间为 O(nB) 期望，B 为整数位宽，辅助空间为 O(B)。

## 边界与验证

遇到目标值可立即返回零。单元素区间不能遗漏，目标可以比所有输入都大。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 线段树 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
