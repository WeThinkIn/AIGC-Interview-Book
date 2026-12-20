# 2209. 用地毯覆盖后的最少白色砖块

[力扣中国站原题](https://leetcode.cn/problems/minimum-white-tiles-after-covering-with-carpets/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

地面由黑白砖组成，可以铺若干条等长且允许重叠的地毯，求最少还会露出多少白砖。

## 按地毯数滚动更新前缀露白数

以使用至多指定条数时各前缀的最少露白数为状态。末砖若不盖就延续同层前一格，若覆盖则用一条地毯盖住末尾固定长度，转到上一层。

## 为什么成立

在当前前缀中，覆盖末砖的地毯向左贴到前缀末端不会损失任何原有覆盖。因而两种情况已经覆盖最优方案，长度不超过所有地毯总长的前缀可直接全部盖住。

## Python 3 实现

```python
class Solution:
    def minimumWhiteTiles(self, floor, numCarpets, carpetLen):
        n = len(floor)
        w = carpetLen
        if numCarpets * w >= n:
            return 0
        dp = [0]
        for x in floor:
            dp.append(dp[-1] + (x == "1"))
        for count in range(1, numCarpets + 1):
            cur = [0] * (n + 1)
            for i in range(count * w + 1, n + 1):
                cur[i] = min(cur[i - 1] + (floor[i - 1] == "1"), dp[i - w])
            dp = cur
        return dp[n]
```

时间为 O(nk)，k 为地毯数，辅助空间为 O(n)。

## 边界与验证

所有地毯加起来足够覆盖全长时直接返回零。首层没有地毯，露白数是前缀中一的数量。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
