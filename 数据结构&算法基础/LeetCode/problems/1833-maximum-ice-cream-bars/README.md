# 1833. 雪糕的最大数量

[力扣中国站原题](https://leetcode.cn/problems/maximum-ice-cream-bars/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

在给定预算内，每件雪糕只能买一次，求最多能买多少件。

## 由低到高按相同价格批量购买

统计每种价格的库存，按价格从小到大依次买尽能支付的数量。当余额连当前单价都不够时停止。

## 为什么成立

若选中的雪糕比某件未选的贵，替换后件数不变且支出不增。反复交换可把最优选择变为价格排序中的一个前缀，分组购买得到最长可支付前缀。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def maxIceCream(self, costs, coins):
        freq = Counter(costs)
        ans = 0
        for p in sorted(freq):
            take = min(coins // p, freq[p])
            ans += take
            coins -= p * take
            if coins < p:
                break
        return ans
```

时间为 O(n+u log u) 期望，u 为不同价格数，辅助空间为 O(u)。

## 边界与验证

预算不足以购买最便宜的雪糕时答案为零。相同价格的最后一组可以只买一部分。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 计数排序 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
