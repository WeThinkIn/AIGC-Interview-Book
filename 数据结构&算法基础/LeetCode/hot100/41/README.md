# 41. 缺失的第一个正数

Hot 100 · 第 17 题 · 普通数组

困难 · 算法 · [原题](https://leetcode.cn/problems/first-missing-positive/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../238/README.md) · [下一题](../73/README.md)

在未排序的整数数组中，找出没有出现过的最小正整数。

**数据范围与要求**　输入有 1 到 100,000 项，允许整个有符号 32 位整数范围。必须达到 O(n) 时间和 O(1) 额外空间。

Python 3 本次推荐[对照解](alternative.py)。与内存击败率最高的版本相比，时间击败率高 5.71 个百分点，内存击败率低 12.03 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 先看[对照解](Alternative.java)。最高成绩的时间和内存击败率均相同，保留并列版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764027576/) | 183/183 | 63 ms | 44.44% | 31.8 MB | 38.25% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764031971/) | 183/183 | 59 ms | 50.15% | 31.9 MB | 26.22% |
| [Python 3 · 第三解](variant.py) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764187036/) | 183/183 | 95 ms | 5.25% | 31.9 MB | 28.20% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764168809/) | 183/183 | 3 ms | 52.50% | 72.9 MB | 31.13% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764231398/) | 183/183 | 0 ms | 100.00% | 72.8 MB | 47.48% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764237228/) | 183/183 | 2 ms | 58.84% | 72.8 MB | 47.48% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764168858/) | 183/183 | 2 ms | 58.24% | 84.1 MB | 27.96% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764231448/) | 183/183 | 2 ms | 59.08% | 83.8 MB | 49.60% |
| [Java · 第三解](Extended.java) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764237253/) | 183/183 | 2 ms | 59.08% | 83.8 MB | 49.60% |

</div>

## 把有效正数放回对应下标

长度为 n 时答案至多为 n+1。把 1 到 n 内的数 x 放到下标 x−1。若目标位置已经有 x，直接停下。最后按序检查第一个错位位置。

### 手推一例

输入为 `nums = [2,2,-1,1]`。

输出 `3`。

把 2 放到第二格，把 1 放到第一格。重复的 2 发现目标格已经是 2 就停止交换。检查时第一、二格都正确，第三格没有 3。

### 为什么成立

每次交换至少使一个有效值永久归位。后续交换不会把已归位的值挤掉，因此总交换次数不超过 n。若所有位置都正确，只剩 n+1 可选。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

出现重复值时若没有目标位置判重，两个相同元素会无限交换。主实现会重排原数组。

### 如何选解法

这里的线性时间和常数额外空间都是题面要求。数组长 n 时只需关心 1 到 n，候选答案最多为 n+1。交换归位适合直接解释，符号标记能避免反复交换。固定宽度整数实现须先排除最小负数再取绝对值。

### Python 3 · 基础解

```python
class Solution:
    def firstMissingPositive(self, nums: list[int]) -> int:
        n = len(nums)
        for i in range(n):
            while 1 <= nums[i] <= n and nums[nums[i] - 1] != nums[i]:
                goal = nums[i] - 1
                nums[goal], nums[i] = nums[i], nums[goal]
        for i, x in enumerate(nums, 1):
            if x != i:
                return i
        return n + 1
```

## 借用元素的符号位记录存在性

先确认一是否存在，再用一替换所有不在有效范围内的元素。遇到值 x 时，把第 x 个位置的数标成负数，最后找首个正位置。

取绝对值可以读回标记前的数。无效值都被已知存在的一替换，合法正数的存在性没有变化。

时间为 O(n)，辅助空间为 O(1)。只能在标记位为正时取负，重复取反会抵消。该版本依旧满足常数辅助空间的要求。

### Python 3 · 对照解

```python
class Solution:
    def firstMissingPositive(self, nums):
        n = len(nums)
        if 1 not in nums:
            return 1
        for i, x in enumerate(nums):
            if x < 1 or x > n:
                nums[i] = 1
        for x in nums:
            i = abs(x) - 1
            if nums[i] > 0:
                nums[i] = -nums[i]
        for i, x in enumerate(nums, 1):
            if x > 0:
                return i
        return n + 1
```

## Python 3 · 先压缩正数区，再按绝对值标记出现情况

先把正数交换到数组前段。若有 m 个正数，答案至多为 m+1。遇到绝对值为 x 且 x 不超过 m 的数时，把第 x 个位置改为负值。最后第一个仍为正数的位置就是缺失值。三个线性扫描共用原数组，时间 O(n)，辅助空间 O(1)。

### Python 3 · 第三解

```python
class Solution:
    def firstMissingPositive(self, nums: list[int]) -> int:
        m = 0
        for i, x in enumerate(nums):
            if x > 0:
                if m != i:
                    nums[m], nums[i] = x, nums[m]
                m += 1
        for i in range(m):
            x = abs(nums[i])
            if x <= m and nums[x - 1] > 0:
                nums[x - 1] = -nums[x - 1]
        for j in range(m):
            if nums[j] > 0:
                return j + 1
        return m + 1
```

## C++ 与 Java 的实现细节

把区间内的每个正数放到值减一的位置，目的地已有相同值时停止，避免重复元素死循环。每次交换至少安置一个数，时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    int firstMissingPositive(vector<int>& nums) {
        int n = nums.size();
        for (int i = 0; i < n; i++) {
            while (nums[i] > 0 && nums[i] <= n && nums[nums[i] - 1] != nums[i]) {
                int x = nums[i];
                nums[i] = nums[x - 1];
                nums[x - 1] = x;
            }
        }
        for (int i = 0; i < n; i++)
            if (nums[i] != i + 1) return i + 1;
        return n + 1;
    }
};
```

## C++ · 先把有效值限制在可安全取绝对值的范围

答案一定在 1 到 n+1 之间。先把负数、零和过大值统一改为 n+1，再把每个有效值对应的位置置为负数。这样即便输入含最小的 32 位整数，取绝对值也不会溢出。最终第一个正数位置对应缺失值。时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    int firstMissingPositive(vector<int>& nums) {
        int n = nums.size();
        for (int i = 0; i < n; i++)
            if (nums[i] <= 0 || nums[i] > n) nums[i] = n + 1;
        for (int i = 0; i < n; i++) {
            int v = nums[i] < 0 ? -nums[i] : nums[i];
            if (v <= n && nums[v - 1] > 0) nums[v - 1] = -nums[v - 1];
        }
        for (int i = 0; i < n; i++)
            if (nums[i] > 0) return i + 1;
        return n + 1;
    }
};
```

## C++ · 从右端淘汰不再有用的值

维护左边已归位的 1 到 left，以及右侧界限 right。若当前值正好等于 left+1，就扩展已归位区间。若该值已经归位、超出候选范围或重复，就用右端最后一个未处理元素覆盖它，同时缩小 right。每丢弃一个无用项，剩下的空位就少一个，最小缺失值至多为新的 right+1。其他情况把当前值换到它的目标位置。每轮都能永久归位一个数或缩小未处理区间，时间 O(n)，额外空间 O(1)。

### C++ · 第三解

```cpp
class Solution {
public:
    int firstMissingPositive(vector<int>& nums) {
        int left = 0, right = nums.size();
        while (left < right) {
            int x = nums[left];
            if (x == left + 1)
                ++left;
            else if (x <= left || x > right || nums[x - 1] == x)
                nums[left] = nums[--right];
            else
                swap(nums[left], nums[x - 1]);
        }
        return left + 1;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int firstMissingPositive(int[] nums) {
        int n = nums.length;
        for (int i = 0; i < n; i++) {
            while (nums[i] > 0 && nums[i] <= n && nums[nums[i] - 1] != nums[i]) {
                int x = nums[i];
                nums[i] = nums[x - 1];
                nums[x - 1] = x;
            }
        }
        for (int i = 0; i < n; i++)
            if (nums[i] != i + 1)
                return i + 1;
        return n + 1;
    }
}
```

## Java · 先把有效值限制在可安全取绝对值的范围

答案一定在 1 到 n+1 之间。先把负数、零和过大值统一改为 n+1，再把每个有效值对应的位置置为负数。这样即便输入含最小的 32 位整数，取绝对值也不会溢出。最终第一个正数位置对应缺失值。时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int firstMissingPositive(int[] nums) {
        int n = nums.length;
        for (int i = 0; i < n; i++)
            if (nums[i] <= 0 || nums[i] > n) nums[i] = n + 1;
        for (int i = 0; i < n; i++) {
            int v = nums[i] < 0 ? -nums[i] : nums[i];
            if (v <= n && nums[v - 1] > 0) nums[v - 1] = -nums[v - 1];
        }
        for (int i = 0; i < n; i++)
            if (nums[i] > 0) return i + 1;
        return n + 1;
    }
}
```

## Java · 从右端淘汰不再有用的值

维护左边已归位的 1 到 left，以及右侧界限 right。若当前值正好等于 left+1，就扩展已归位区间。若该值已经归位、超出候选范围或重复，就用右端最后一个未处理元素覆盖它，同时缩小 right。每丢弃一个无用项，剩下的空位就少一个，最小缺失值至多为新的 right+1。其他情况把当前值换到它的目标位置。每轮都能永久归位一个数或缩小未处理区间，时间 O(n)，额外空间 O(1)。

### Java · 第三解

```java
class Solution {
    public int firstMissingPositive(int[] nums) {
        int left = 0, right = nums.length;
        while (left < right) {
            int x = nums[left];
            if (x == left + 1)
                ++left;
            else if (x <= left || x > right || nums[x - 1] == x)
                nums[left] = nums[--right];
            else {
                nums[left] = nums[x - 1];
                nums[x - 1] = x;
            }
        }
        return left + 1;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 46 组、Python 3 · 第三解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组、Java · 第三解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 37,448 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 41` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
