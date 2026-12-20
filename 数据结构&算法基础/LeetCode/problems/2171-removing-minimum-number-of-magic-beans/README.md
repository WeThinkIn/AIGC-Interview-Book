# 2171. 拿出最少数目的魔法豆

[力扣中国站原题](https://leetcode.cn/problems/removing-minimum-number-of-magic-beans/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

只能从袋中取走豆子，要求操作后各个非空袋中的豆子数量相同，求最少取走多少颗。

## 枚举每个非空袋最终保留的数量

排序后把每个数作为目标数量，前面的袋子清空，后面的袋子各保留这个数量。用总数减去最大的保留总数。

## 为什么成立

给定一个目标时，能达到目标的袋子都应当保留。若最小保留袋的原始数量比目标还多，增加目标直到该数量只会改善结果，所以只需枚举原有数量。

## Python 3 实现

```python
class Solution:
    def minimumRemoval(self, beans):
        beans.sort()
        n = len(beans)
        return sum(beans) - max(x * (n - i) for i, x in enumerate(beans))
```

时间为 O(n log n)，辅助空间为 O(n)，来自排序。

## 边界与验证

同一数量反复出现时最靠左的位置给出最大袋数。单袋无须取出豆子。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 枚举 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
