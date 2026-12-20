# 1024. 视频拼接

[力扣中国站原题](https://leetcode.cn/problems/video-stitching/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

允许剪切视频片段，求连续覆盖从零到 T 的最少片段数。

## 按起点记录最远结束时间并贪心扩展

每个起点只保留结束时间最远的片段。扫描到已选片段的覆盖边界时，选择所有可衔接片段中能把范围扩到最远的一段。

## 为什么成立

对于同样的选取次数，覆盖越远，后续可接入的片段集合只会扩大。每次选最远端点即可使当前片段数下的覆盖范围最大。

## Python 3 实现

```python
class Solution:
    def videoStitching(self, clips, time):
        reach = [0] * time
        for x, y in clips:
            if x < time:
                reach[x] = max(reach[x], y)
        end = far = used = 0
        for t in range(time):
            far = max(far, reach[t])
            if t == end:
                if far <= t:
                    return -1
                end = far
                used += 1
                if end >= time:
                    break
        return used
```

时间为 O(n+T)，辅助空间为 O(T)。

## 边界与验证

若到达边界却无法前进，必有缺口。恰好从当前端点开始的片段可以使用。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
