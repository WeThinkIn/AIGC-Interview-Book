# 1. 两数之和

Hot 100 · 第 1 题 · 哈希

简单 · 算法 · [原题](https://leetcode.cn/problems/two-sum/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [下一题](../49/README.md)

从无序数组中找出和为目标值的两个数，返回它们的下标。

**数据范围与要求**　有 2 到 10,000 个整数，数值和目标的绝对值都不超过 10⁹。恰有一组解，两个下标必须不同，返回顺序不限。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/two-sum/submissions/764025658/) | 66/66 | 0 ms | 100.00% | 20.2 MB | 55.34% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/two-sum/submissions/764026124/) | 66/66 | 0 ms | 100.00% | 20.3 MB | 30.71% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/two-sum/submissions/764165400/) | 66/66 | 1 ms | 81.07% | 15.1 MB | 8.44% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/two-sum/submissions/764227635/) | 66/66 | 0 ms | 100.00% | 14.1 MB | 69.87% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/two-sum/submissions/764165458/) | 66/66 | 4 ms | 37.30% | 46.2 MB | 72.88% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/two-sum/submissions/764186699/) | 66/66 | 1 ms | 99.86% | 46.2 MB | 75.23% |

</div>

## 先查补数，再登记下标

固定右端点 i 后，左端点的值已经确定为 target - nums[i]。逐个向左找会反复检查同一段前缀，可以把前缀压成一张从值到下标的表。

以 [4, -2, 7, 4]、目标 8 为例。第一次看到 4 时表为空，不能直接返回。读到末尾的 4 时，表中已有 4 → 0，于是返回 [0, 3]。

### 手推一例

输入为 `nums = [6,1,5,3]`，`target = 7`。

一种合法输出 `[0,1]`。

读到 6 时，表中还没有需要的 1，先记下 6 的位置。读到 1 时，补数 6 已在下标 0。即使后面还有别的数，这一对下标已经满足要求。

### 为什么成立

处理位置 i 之前，表中每个下标都严格小于 i。命中时自然不会重复使用同一个元素。反过来，设合法答案是 p < q，扫描到 q 时补数已经出现过，因此一定能找到一组答案。重复值覆盖旧下标不影响和的正确性。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(n)`。

字典的查找与插入按平均常数时间计算。对任意顺序的输入，答案可能依赖最后一个元素，最坏需要线性读取。若只保留常数个变量，可以枚举两两组合，时间升至 O(n²)。直接排序会打乱原下标，同样需要处理下标映射。

### 边界条件

把当前值先写入表，会让 [3, 3]、目标 6 在第一步返回 [0, 0]。测试会检查两个下标不同，并用全枚举核对 600 组随机输入。

### 如何选解法

嵌套枚举只要几个变量，但最坏要试 n(n−1)/2 对。把已读过的数和下标存起来，用 O(n) 空间把期望时间降到 O(n)。开放寻址的版本仍要处理冲突。如果大量键挤到同一区域，单次查找可能需要连续探测多个位置。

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

### C++ · 基础解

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

## C++ · 用扁平索引表保存已扫描的下标

按输入规模分配不超过一半装载率的数组，空槽保存 −1。补数与已有值通过原数组完整比较，冲突时依次向后查找。先查询、再登记，保证不重复使用同一位置。均匀散列时期望时间 O(n)，集中冲突时最坏 O(n²)，辅助空间 O(n)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<int> twoSum(vector<int>& nums, int target) {
        int size = 4;
        while (size < 2 * nums.size())
            size *= 2;
        vector<int> slots(size, -1);
        int mask = size - 1;
        auto index = [&](int x) {
            unsigned int u = (unsigned int)x * 2654435769u;
            return int((u ^ (u >> 16)) & mask);
        };
        for (int i = 0; i < nums.size(); ++i) {
            int want = target - nums[i];
            int at = index(want);
            while (slots[at] != -1) {
                int j = slots[at];
                if (nums[j] == want) return {j, i};
                at = (at + 1) & mask;
            }
            at = index(nums[i]);
            while (slots[at] != -1 && nums[slots[at]] != nums[i])
                at = (at + 1) & mask;
            slots[at] = i;
        }
        return {};
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 用原始整型数组实现开放寻址

把数组下标加一写入散列表，以零表示空槽。先找补数，再插入当前值，避免同一元素被重复使用。散列冲突时向后探测，只有完整整数相同才算命中。负数也参与完整比较。空间 O(n)，散列均匀时期望时间 O(n)，集中冲突时最坏 O(n²)。

### Java · 对照解

```java
class Solution {
    private static int hash(int x) {
        int h = x * 0x9e3779b9;
        return h ^ (h >>> 16);
    }
    public int[] twoSum(int[] nums, int target) {
        int size = 4;
        while (size < nums.length * 2)
            size <<= 1;
        int mask = size - 1;
        int[] index = new int[size];
        for (int i = 0; i < nums.length; i++) {
            int v = nums[i], want = target - v;
            int p = hash(want) & mask;
            while (index[p] != 0) {
                int j = index[p] - 1;
                if (nums[j] == want) return new int[] {j, i};
                p = (p + 1) & mask;
            }
            p = hash(v) & mask;
            while (index[p] != 0 && nums[index[p] - 1] != v)
                p = (p + 1) & mask;
            index[p] = i + 1;
        }
        return new int[0];
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,405 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 1` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
