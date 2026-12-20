# 1186. 删除一次得到子数组最大和

[力扣中国站原题](https://leetcode.cn/problems/maximum-subarray-sum-with-one-deletion/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

选择一段连续子数组，允许最多删除其中一个元素，要求余下非空，求最大和。

## 并行维护未删除和已删除一次的后缀和

未删除状态在重新开始和继续累加之间取最大。已删除状态可在当前删除，沿用此前未删的结果，也可继续累加此前已经删除过的结果。

## 为什么成立

删除发生在末尾或更早位置，两种情况覆盖所有能改善未删除方案的选择。若删除的只是区间首项，直接从下一项重新开始即可取得同样结果。

## Python 3 实现

```python
class Solution:
    def maximumSum(self, arr):
        keep = best = arr[0]
        drop = float("-inf")
        for i in range(1, len(arr)):
            x = arr[i]
            drop = max(keep, drop + x)
            keep = max(x, keep + x)
            best = max(best, drop, keep)
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

初始化已删状态为负无穷，保证不会把空数组的零当作合法答案。全负数时返回最大单项。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
