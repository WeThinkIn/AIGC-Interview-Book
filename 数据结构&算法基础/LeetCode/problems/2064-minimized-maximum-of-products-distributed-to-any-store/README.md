# 2064. 分配给商店的最多商品的最小值

[力扣中国站原题](https://leetcode.cn/problems/minimized-maximum-of-products-distributed-to-any-store/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

每家店至多接收一种商品，将全部商品分完并最小化单店持有的最大数量。

## 二分单店上限并累加各品类需要的店数

用总数除以店数向上取整作下界，单类最大数量作上界。给定容量时对每一类的数量分别做向上取整除法，求最少所需店数。

## 为什么成立

不同种类不能共用店，所以各类至少需要的店数可相加，按容量装满再分余量即可达到。容量增大所需店数不会增加，二分首个可行值即可。

## Python 3 实现

```python
class Solution:
    def minimizedMaximum(self, n, quantities):
        lo = (sum(quantities) + n - 1) // n
        hi = max(quantities)
        while lo < hi:
            mid = (lo + hi) // 2
            if sum((x - 1) // mid + 1 for x in quantities) <= n:
                hi = mid
            else:
                lo = mid + 1
        return lo
```

时间为 O(m log(U+1))，U 为单类最大数量，辅助空间为 O(1)。

## 边界与验证

允许商店不接收商品。题目保证店数不少于商品种类数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
