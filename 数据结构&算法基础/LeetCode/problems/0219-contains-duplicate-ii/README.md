# 219. 存在重复元素 II

[力扣中国站原题](https://leetcode.cn/problems/contains-duplicate-ii/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0201-0300.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/contains-duplicate-ii/submissions/764042565/)已核对 72/72 个用例。运行时间 55 ms，击败 **51.26%**，内存 35.8 MB，击败 82.73%。 [查看同语言对比](../../官方判题.md)

判断是否存在值相同且下标距离不超过 k 的两个不同元素。

## 只保留最近 k 个元素

读到新元素时先查前面至多 k 个值组成的集合，然后将新值加入，移出下一轮不再可用的最早元素。

## 为什么成立

若尚未返回真，当前窗口内必无重复，移出一个值不会误删仍在窗口的副本。每个合法配对都会在较晚的位置被检查。

## Python 3 实现

```python
class Solution:
    def containsNearbyDuplicate(self, nums, k):
        if k == 0:
            return False
        window = set()
        for i, x in enumerate(nums):
            if x in window:
                return True
            window.add(x)
            if i >= k:
                window.remove(nums[i - k])
        return False
```

时间为 平均 O(n)，辅助空间为 O(min(n,k))。

## 对照实现 · 记录每个数上次出现的位置

用字典保存每个值最近的下标。读到相同值时先比较距离，再把下标改成当前位置。

在所有同值前驱中，最近的那个距离最短。若它仍然超过 k，其余位置也不可能合格。

时间为 期望 O(n)，辅助空间为 O(n)。k 为零时无解。保留全部不同值的最近位置可以省去每轮移除过期元素的操作，但可能多用空间。

```python
class Solution:
    def containsNearbyDuplicate(self, nums, k):
        if not k:
            return False
        last = {}
        for i, x in enumerate(nums):
            if i - last.get(x, -k - 1) <= k:
                return True
            last[x] = i
        return False
```

## 边界与验证

先查询再淘汰，才能发现距离恰为 k 的配对。k 为零时不可能满足不同下标。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
