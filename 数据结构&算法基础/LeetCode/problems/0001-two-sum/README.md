# 1. 两数之和

[力扣中国站原题](https://leetcode.cn/problems/two-sum/) · 简单 · 哈希 · [主实现](solution.py) · [对照实现](alternative.py) · [同类题](../../Hot100.md)

本次实测优先选用[主实现](solution.py)。时间击败百分比相同，内存击败百分比更高。[本题判题记录](https://leetcode.cn/problems/two-sum/submissions/764025658/)已核对 66/66 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.2 MB，击败 55.34%。 [查看同语言对比](../../官方判题.md)

在无序整数数组中找两个不同下标，使两项之和为目标值。题目保证恰好一组解，返回顺序不限。

## 先查补数，再登记下标

固定右端点 `i` 后，左端点的值已经确定为 `target - nums[i]`。逐个向左找会反复检查同一段前缀，可以把前缀压成一张从值到下标的表。

以 `[4, -2, 7, 4]`、目标 `8` 为例。第一次看到 `4` 时表为空，不能直接返回。读到末尾的 `4` 时，表中已有 `4 → 0`，于是返回 `[0, 3]`。

## 为什么成立

处理位置 `i` 之前，表中每个下标都严格小于 `i`。命中时自然不会重复使用同一个元素。反过来，设合法答案是 `p < q`，扫描到 `q` 时补数已经出现过，因此一定能找到一组答案。重复值覆盖旧下标不影响和的正确性。

## Python 3 实现

完整实现可直接在对应题目的 Python 3 编辑器中使用。

```python
class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        seen = {}
        for i, value in enumerate(nums):
            other = target - value
            if other in seen:
                return [seen[other], i]
            seen[value] = i
```

时间复杂度为 `期望 O(n)`，辅助空间为 `O(n)`。

字典的查找与插入按平均常数时间计算。对任意顺序的输入，答案可能依赖最后一个元素，最坏需要线性读取。若只保留常数个变量，可以枚举两两组合，时间升至 `O(n²)`。直接排序会打乱原下标，同样需要处理下标映射。

可对照[另一种写法](alternative.py)，用一次 get 取得补数下标，必须用 is not None 区分下标 0。 该版本的[官方记录](https://leetcode.cn/problems/two-sum/submissions/764026124/)显示运行时间击败 100.00%，内存击败 30.71%。

## 对照实现 · 一次查表取得左下标

将字典的 get 方法保存在局部变量中。补数出现过时可以直接拿到它的下标，未出现时得到 None。判断条件必须写成 is not None，最靠左的合法下标恰好可能为零。期望时间 O(n)，辅助空间 O(n)。

```python
class Solution:
    def twoSum(self, nums: list[int], target: int) -> list[int]:
        seen = {}
        lookup = seen.get
        for right, value in enumerate(nums):
            left = lookup(target - value)
            if left is not None:
                return [left, right]
            seen[value] = right
```

## 边界与验证

把当前值先写入表，会让 `[3, 3]`、目标 `6` 在第一步返回 `[0, 0]`。测试会检查两个下标不同，并用全枚举核对 600 组随机输入。

主实现已通过本地测试。力扣中国站官方通过。 [提交 764025658](https://leetcode.cn/problems/two-sum/submissions/764025658/) 的运行时间击败 100.00%，内存击败 55.34%。 [查看验证记录](verification.json)

[回到题解目录](../../README.md) · [两种实现的本地对比](../../本地对比.md) · [复习相关原理](../../../03_排序查找哈希高频考点.md#q-017)
