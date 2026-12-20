# 887. 鸡蛋掉落

[力扣中国站原题](https://leetcode.cn/problems/super-egg-drop/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

给定鸡蛋数和楼层数，求最坏情况下确定临界楼层的最少测试次数。

## 用组合数计算可覆盖楼层并二分次数

反过来估计 m 次测试能区分的楼层数。用递推累加组合数 C(m,1) 到 C(m,k)，达到楼层数就停止，二分满足条件的最少次数。

## 为什么成立

第一试碎了就用少一个鸡蛋查下方，未碎就用原有鸡蛋查上方，覆盖数为两种剩余能力之和再加当前一层。这个递推配合零次和零蛋的边界，正好得到组合数的前缀和。

## Python 3 实现

```python
class Solution:
    def superEggDrop(self, k, n):
        def enough(moves):
            choose = 1
            total = 0
            for i in range(1, min(k, moves) + 1):
                choose = choose * (moves - i + 1) // i
                total += choose
                if total >= n:
                    return True
            return False

        lo, hi = 1, n
        while lo < hi:
            mid = (lo + hi) // 2
            if enough(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo
```

时间为 O(k log(n+1))，辅助空间为 O(1)，按题设范围。

## 边界与验证

一枚鸡蛋只能逐层试，因此 n 次始终是安全上界。可累加项数不超过测试次数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 二分查找 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
