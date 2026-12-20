# 920. 播放列表的数量

[力扣中国站原题](https://leetcode.cn/problems/number-of-music-playlists/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

构造指定长度的歌单，每首歌至少出现一次，重复播放前至少要隔开 k 首歌。

## 按已播放的不同歌曲数递推

从空歌单开始，用 dp[j] 表示当前长度下出现过 j 首不同歌曲的方案数。逆序更新，分别计算加入新歌和重播旧歌的方案。

## 为什么成立

首次加入时可从 n−j+1 首新歌中选。重播时最近 k 首不能选择，且合法歌单的这 k 首互异，因此可选数量是 max(0,j−k)。

## Python 3 实现

```python
class Solution:
    def numMusicPlaylists(self, n, goal, k):
        mod = 10**9 + 7
        dp = [1] + [0] * n
        for size in range(1, goal + 1):
            for j in range(min(size, n), 0, -1):
                dp[j] = (dp[j - 1] * (n - j + 1) + dp[j] * max(0, j - k)) % mod
            dp[0] = 0
        return dp[n]
```

时间为 O(n·goal)，辅助空间为 O(n)。

## 边界与验证

k 为零允许连续重播。非空歌单不能出现零种歌曲，每轮结束要清零首项。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划 · 组合数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
