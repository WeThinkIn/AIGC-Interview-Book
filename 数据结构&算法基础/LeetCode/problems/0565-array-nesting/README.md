# 565. 数组嵌套

[力扣中国站原题](https://leetcode.cn/problems/array-nesting/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/array-nesting/submissions/764161709/)已核对 885/885 个用例。运行时间 33 ms，击败 **100.00%**，内存 30.2 MB，击败 46.67%。 [查看同语言对比](../../官方判题.md)

求一个下标排列中不断跳转可访问的最多不同元素数。

## 用可逆的按位取反标记每个环

沿下标跳转，每经过一个数就把它取反变成负数，遇到标记时结束并更新最大长度。扫描完后再对所有值取反恢复。

## 为什么成立

排列的每个点入度和出度均为一，所以图恰好分解成互不相交的环。第一次进入任一环会走遍它的每个位置一次，其后不再重复枚举。

## Python 3 实现

```python
class Solution:
    def arrayNesting(self, nums):
        best = 0
        for i in range(len(nums)):
            count = 0
            while nums[i] >= 0:
                nxt = nums[i]
                nums[i] = ~nxt
                i = nxt
                count += 1
            if count > best:
                best = count
        for j, x in enumerate(nums):
            nums[j] = ~x
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 对照实现 · 用字节数组标记环，按剩余规模提前结束

利用排列恰由不相交环组成的性质，沿每个未访问位置向前走并标记。记住尚未访问的总数，若已不会产生更长环就提前结束。

每个值只出现一次，未访问节点出发的路径会回到起点。所有剩余环加起来只有剩余节点那么长，因此一旦最大环不短于该总数，就可结束。

时间为 O(n)，辅助空间为 O(n)。额外的访问数组避免改写与恢复输入。自环长度为一，仍要计入答案。

```python
class Solution:
    def arrayNesting(self, nums):
        seen = bytearray(len(nums))
        best = 0
        remaining = len(nums)
        for i, flag in enumerate(seen):
            if flag:
                continue
            k = 0
            while not seen[i]:
                seen[i] = 1
                i = nums[i]
                k += 1
            remaining -= k
            if k > best:
                best = k
            if best >= remaining:
                break
        return best
```

## 边界与验证

用取反可以标记零，取负不能。算法会暂时改动数组，返回前完成还原。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
