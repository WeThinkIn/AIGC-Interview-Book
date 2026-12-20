# 1376. 通知所有员工所需的时间

[力扣中国站原题](https://leetcode.cn/problems/time-needed-to-inform-all-employees/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

负责人向直属下属同时传达消息，求所有员工都收到消息的最早时间。

## 沿直属下级关系传递收到通知的时间

按管理者分组构建下属列表。负责人收到消息的时刻为零，所有直属下级的收信时刻为上级的收信时刻加上传达用时。

## 为什么成立

每名员工只有一条从负责人到自己的传递路径。不同分支并行传播，最晚收到消息的员工决定总时长。

## Python 3 实现

```python
class Solution:
    def numOfMinutes(self, n, headID, manager, informTime):
        children = [[] for _ in range(n)]
        for i, p in enumerate(manager):
            if p != -1:
                children[p].append(i)
        stack = [(headID, 0)]
        ans = 0
        while stack:
            i, t = stack.pop()
            ans = max(ans, t)
            end = t + informTime[i]
            for j in children[i]:
                stack.append((j, end))
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

负责人没有上级。只有一名员工时无需传达，结果为零。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
