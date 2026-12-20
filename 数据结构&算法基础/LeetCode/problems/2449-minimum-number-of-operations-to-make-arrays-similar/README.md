# 2449. 使数组相似的最少操作次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-operations-to-make-arrays-similar/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

一次可以把一个元素减二、另一个元素加二，求使两个数组的数值多重集合相同所需的最少操作数。

## 按奇偶分别排序配对并计算总盈余

按奇偶性优先、值次之排序两个数组，按同一排名配对。只累加原数大于目标数时多出的数量，最后除以二。

## 为什么成立

每个元素的奇偶性不变，同组间交叉配对不会比顺序配对的绝对距离和更小。总和守恒使总盈余等于总缺口，每次将两单位从盈余项转给不足项即可达到盈余除以二的下界。

## Python 3 实现

```python
class Solution:
    def makeSimilar(self, nums, target):
        def order(x):
            return (x % 2, x)

        nums.sort(key=order)
        target.sort(key=order)
        return sum(x - y for x, y in zip(nums, target) if x > y) // 2
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

题目保证能够转换，所以两边同奇偶的元素数量相同且总和一致。两个输入数组会被原地排序。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
