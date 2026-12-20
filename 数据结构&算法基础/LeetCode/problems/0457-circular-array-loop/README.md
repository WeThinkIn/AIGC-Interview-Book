# 457. 环形数组是否存在循环

[力扣中国站原题](https://leetcode.cn/problems/circular-array-loop/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/circular-array-loop/submissions/764050457/)已核对 46/46 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 85.19%。 [查看同语言对比](../../官方判题.md)

环形数组给出带方向的跳步，判断是否存在方向一致且长度大于一的循环。

## 同向快慢指针与原地清理

固定起点的方向，用快慢指针搜索，只沿同向边移动并排除自环。若无法形成环，把本次可达的同向路径逐项标零。

## 为什么成立

同向图中每个点的后继唯一，快慢指针相遇等价于进入合法环。失败路径上的点继续走也只会遇到相同终点，可安全排除，故总扫描次数为线性。

## Python 3 实现

```python
class Solution:
    def circularArrayLoop(self, nums):
        n = len(nums)
        for start in range(n):
            if not nums[start]:
                continue
            sign = nums[start]

            def step(i):
                if i < 0 or nums[i] * sign <= 0:
                    return -1
                j = (i + nums[i]) % n
                return j if j != i else -1

            slow = fast = start
            while True:
                slow = step(slow)
                fast = step(step(fast))
                if slow < 0 or fast < 0:
                    break
                if slow == fast:
                    return True
            i = start
            while nums[i] * sign > 0:
                j = (i + nums[i]) % n
                nums[i] = 0
                i = j
        return False
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

清理前先算出下一下标。输入原本不含零，零可用作排除标记，数组将被修改。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · Floyd 判圈算法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
