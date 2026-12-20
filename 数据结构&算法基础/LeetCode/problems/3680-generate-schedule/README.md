# 3680. 生成赛程

[力扣中国站原题](https://leetcode.cn/problems/generate-schedule/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3601-3700.md)

安排双循环比赛，让任意两队各主客场对赛一次，并保证没有队伍连续两天出场。

## 用轮转赛程生成配对，再选择不冲突的轮首比赛

六队以上先按固定一队、其余队伍轮转的方式产生单循环轮次。每轮内部队伍不重复，选出与上轮最后一场无交集的一场放在轮首，第二遍交换主客。五队时按模五的四个差值分组。

## 为什么成立

每轮至少三场时，上轮末场最多与其中两场冲突。五队时固定差值有五条有向边，上一场至多排除四条，选好起点再用不等于正负差值的步长轮转，连续两场就不相交。

## Python 3 实现

```python
class Solution:
    def generateSchedule(self, n):
        if n < 5:
            return []
        schedule = []
        if n == 5:
            for delta in range(1, 5):
                step = 2 if delta in (1, 4) else 1
                for start in range(5):
                    if not schedule or not set(schedule[-1]) & {
                        start,
                        (start + delta) % 5,
                    }:
                        break
                for i in range(5):
                    x = (start + step * i) % 5
                    schedule.append([x, (x + delta) % 5])
            return schedule
        teams = list(range(n))
        if n % 2:
            teams.append(-1)
        rounds = []
        for _ in range(len(teams) - 1):
            pairs = []
            for i in range(len(teams) // 2):
                a, b = teams[i], teams[-1 - i]
                if a >= 0 and b >= 0:
                    pairs.append((a, b))
            rounds.append(pairs)
            teams[1:] = [teams[-1]] + teams[1:-1]
        for reverse in (False, True):
            for pairs in rounds:
                if schedule:
                    for i, (a, b) in enumerate(pairs):
                        if a not in schedule[-1] and b not in schedule[-1]:
                            pairs[0], pairs[i] = pairs[i], pairs[0]
                            break
                schedule.extend([[b, a] if reverse else [a, b] for a, b in pairs])
        return schedule
```

时间为 O(n²)，辅助空间为 O(n²) 含轮次表。

## 边界与验证

两三队无法产生连续两场不相交的比赛，四队时每一场都强制下一场使用另外两队，无法遍历全部组合。奇数队用虚拟队表示轮空。

本地通过 2 组公开输入和 49 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
