# 1598. 文件夹操作日志搜集器

[力扣中国站原题](https://leetcode.cn/problems/crawler-log-folder/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

给定若干进入子目录、退回父目录和停留操作，求最后返回根目录的最少步数。

## 只维护相对根目录的深度

进入子目录时深度加一，退回父目录时减一但不低于零，停留时保持不变。

## 为什么成立

每次返回父目录只能减少一级深度。从最终位置连续向上走恰好需要当前深度步，因此不必保存路径名称。

## Python 3 实现

```python
class Solution:
    def minOperations(self, logs):
        depth = 0
        for action in logs:
            if action == "../":
                depth = max(depth - 1, 0)
            elif action != "./":
                depth += 1
        return depth
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

在根目录执行返回上级仍留在根目录，不能产生负深度。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
