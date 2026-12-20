# 2100. 适合野炊的日子

[力扣中国站原题](https://leetcode.cn/problems/find-good-days-to-rob-the-bank/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

找出前面指定天数内指数不升且后面指定天数内指数不降的所有可选日期。

## 同步记录左右两个区间中最后一次违例的下标

将右端点 j 和候选日 i 保持固定间距。记录截至 i 的最近一次上升，以及截至 j 的最近一次下降。只有两次违例都在相应窗口外时才收录 i。

## 为什么成立

左侧非递增要求从 i−time+1 到 i 没有上升边，右侧非递减要求从 i+1 到 j 没有下降边。两者分别用最近一次违例的位置就能完全判断。

## Python 3 实现

```python
class Solution:
    def goodDaysToRobBank(self, security, time):
        n = len(security)
        if time == 0:
            return list(range(n))
        if 2 * time >= n:
            return []
        ans = []
        rise = -1
        fall = -1
        for j in range(1, n):
            i = j - time
            if i > 0 and security[i] > security[i - 1]:
                rise = i
            if security[j] < security[j - 1]:
                fall = j
            if i >= time and rise <= i - time and fall <= i:
                ans.append(i)
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

允许相等。时间窗口为零时每天都符合要求，数组太短时没有合法中心。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
