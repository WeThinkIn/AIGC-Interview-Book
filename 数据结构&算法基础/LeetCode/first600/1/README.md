# 1. 两数之和

简单 · 算法 · [原题](https://leetcode.cn/problems/two-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [下一题](../2/README.md)

在无序整数数组中找两个不同下标，使两项之和为目标值。题目保证恰好一组解，返回顺序不限。

Python 3 推荐先看[基础解](main.py)。时间击败百分比相同，内存击败百分比更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/two-sum/submissions/764025658/) | 66/66 | 0 ms | 100.00% | 20.2 MB | 55.34% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/two-sum/submissions/764026124/) | 66/66 | 0 ms | 100.00% | 20.3 MB | 30.71% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/two-sum/submissions/764165400/) | 66/66 | 1 ms | 81.07% | 15.1 MB | 8.44% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/two-sum/submissions/764165458/) | 66/66 | 4 ms | 37.30% | 46.2 MB | 72.88% |

</div>

## 先查补数，再登记下标

固定右端点 i 后，左端点的值已经确定为 target - nums[i]。逐个向左找会反复检查同一段前缀，可以把前缀压成一张从值到下标的表。

以 [4, -2, 7, 4]、目标 8 为例。第一次看到 4 时表为空，不能直接返回。读到末尾的 4 时，表中已有 4 → 0，于是返回 [0, 3]。

### 为什么成立

处理位置 i 之前，表中每个下标都严格小于 i。命中时自然不会重复使用同一个元素。反过来，设合法答案是 p < q，扫描到 q 时补数已经出现过，因此一定能找到一组答案。重复值覆盖旧下标不影响和的正确性。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(n)`。

字典的查找与插入按平均常数时间计算。对任意顺序的输入，答案可能依赖最后一个元素，最坏需要线性读取。若只保留常数个变量，可以枚举两两组合，时间升至 O(n²)。直接排序会打乱原下标，同样需要处理下标映射。

### 边界条件

把当前值先写入表，会让 [3, 3]、目标 6 在第一步返回 [0, 0]。测试会检查两个下标不同，并用全枚举核对 600 组随机输入。

### Python 3 · 基础解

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

## 一次查表取得左下标

将字典的 get 方法保存在局部变量中。补数出现过时可以直接拿到它的下标，未出现时得到 None。判断条件必须写成 is not None，最靠左的合法下标恰好可能为零。期望时间 O(n)，辅助空间 O(n)。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

C++ 和 Java 都先查询补数，再登记当前下标。两个数相同时，查到的一定是先前出现的位置。哈希查询期望总时间 O(n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<int> twoSum(vector<int>& nums, int target) {
        unordered_map<int, int> seen;
        seen.reserve(nums.size());
        for (int i = 0; i < nums.size(); ++i) {
            auto pos = seen.find(target - nums[i]);
            if (pos != seen.end()) return {pos->second, i};
            seen[nums[i]] = i;
        }
        return {};
    }
};
```

### Java

```java
class Solution {
    public int[] twoSum(int[] nums, int target) {
        Map<Integer, Integer> seen = new HashMap<>();
        for (int i = 0; i < nums.length; i++) {
            Integer j = seen.get(target - nums[i]);
            if (j != null)
                return new int[] {j, i};
            seen.put(nums[i], i);
        }
        return new int[0];
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
