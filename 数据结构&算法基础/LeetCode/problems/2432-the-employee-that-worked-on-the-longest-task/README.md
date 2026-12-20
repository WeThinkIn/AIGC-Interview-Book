# 2432. 处理用时最长的那个任务的员工

[力扣中国站原题](https://leetcode.cn/problems/the-employee-that-worked-on-the-longest-task/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

工作记录按时间排列，求完成单次最长任务的员工，平局时选编号较小者。

## 将相邻完成时刻相减得到单次用时

从零时刻开始，每条记录的结束时刻减去上一条结束时刻就是该次任务用时。比较时先按时长降序，再按编号升序。

## 为什么成立

所有任务连续执行且每一项的起点就是前一项终点，故相邻差精确还原任务时长。扫描后保存了两层排序条件下的最佳记录。

## Python 3 实现

```python
class Solution:
    def hardestWorker(self, n, logs):
        last = 0
        longest = 0
        winner = n
        for worker, end in logs:
            time = end - last
            if time > longest or time == longest and worker < winner:
                longest = time
                winner = worker
            last = end
        return winner
```

时间为 O(m)，m 为日志条数，辅助空间为 O(1)。

## 边界与验证

同一员工可能完成多项任务，比较的是单次最长时间，不能把多次用时累加。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
