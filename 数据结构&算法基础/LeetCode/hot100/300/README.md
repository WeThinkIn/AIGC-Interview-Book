# 300. 最长递增子序列

Hot 100 · 第 87 题 · 动态规划

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-increasing-subsequence/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../139/README.md) · [下一题](../152/README.md)

求数组中最长严格递增子序列的长度。

**数据范围与要求**　有 1 到 2,500 个整数，每项在 −10,000 到 10,000 之间。子序列允许跳过元素，保留的值必须严格递增。进阶目标为 O(n log n) 时间。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 0.02 个百分点，内存击败率低 29.27 个百分点。官网显示的耗时均为 4 ms，此处按击败率区分。若优先内存，可看[对照解](variant.py)。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 0.0076 个百分点，内存击败率低 89.86 个百分点。官网显示的耗时均为 2 ms，此处按击败率区分。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/longest-increasing-subsequence/submissions/764030679/) | 57/57 | 4 ms | 92.53% | 19.2 MB | 58.53% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/longest-increasing-subsequence/submissions/764236225/) | 57/57 | 4 ms | 92.51% | 19.1 MB | 87.80% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/longest-increasing-subsequence/submissions/764185447/) | 57/57 | 1 ms | 84.12% | 14.1 MB | 46.40% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/longest-increasing-subsequence/submissions/764236243/) | 57/57 | 0 ms | 100.00% | 13.6 MB | 99.76% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/longest-increasing-subsequence/submissions/764185501/) | 57/57 | 2 ms | 99.86% | 45.6 MB | 9.20% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/longest-increasing-subsequence/submissions/764236265/) | 57/57 | 2 ms | 99.85% | 44.8 MB | 99.05% |

</div>

## 每种长度只保存最小可能结尾

tails[i] 表示长度 i+1 的递增子序列可能拥有的最小结尾。新值更大时直接追加，否则二分查找第一个大于等于它的位置并替换。

### 手推一例

输入为 `nums = [4,1,3,3,2,5]`。

输出 `3`。

最小结尾数组依次变为 [4]、[1]、[1,3]、[1,3]、[1,2]、[1,2,5]。第二个 3 只能替换已有的 3，不能延长严格递增子序列。

### 为什么成立

相同长度下，结尾越小，未来能接上的元素就越多。替换点左边的结尾严格更小，因此新值确实可以构成该长度的子序列。替换不会破坏更长序列已经存在的事实。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

重复值应使用左边界。tails 中各位置可能来自不同的历史序列，它本身未必是原数组的一个子序列。

### 如何选解法

对每种长度只保留最小尾值，再用二分找到第一个大于或等于当前数的位置。相等时替换而不延长，保证严格递增。复用输入前缀可以节省数组空间，但会改写原数列。若需要输出一条真实子序列，还要维护前驱信息。

### Python 3 · 基础解

```python
from bisect import bisect_left


class Solution:
    def lengthOfLIS(self, nums):
        tails = []
        for x in nums:
            if not tails or x > tails[-1]:
                tails.append(x)
            else:
                tails[bisect_left(tails, x)] = x
        return len(tails)
```

## Python 3 · 用已读前缀存储各长度的最小结尾

把长度为 k 的递增子序列的最小结尾保存在输入数组第 k−1 位。二分寻找首个不小于当前值的位置，写入处一定在已经读过的前缀中，尚未访问的元素保持原样。时间 O(n log(n+1))，辅助空间 O(1)。若需要保留原数组，可选基础解。

### Python 3 · 对照解

```python
from bisect import bisect_left


class Solution:
    def lengthOfLIS(self, nums):
        size = 0
        for x in nums:
            pos = bisect_left(nums, x, 0, size)
            nums[pos] = x
            if pos == size:
                size += 1
        return size
```

## C++ 与 Java 的实现细节

每个长度只保留可达到的最小末尾。二分找首个不小于当前值的位置替换，重复值不会增加严格递增长度。时间 O(n log n)，空间 O(n)。

### C++ · 基础解

```cpp
class Solution {
public:
    int lengthOfLIS(vector<int>& nums) {
        vector<int> tail;
        tail.reserve(nums.size());
        for (int x : nums) {
            auto p = lower_bound(tail.begin(), tail.end(), x);
            if (p == tail.end())
                tail.push_back(x);
            else
                *p = x;
        }
        return tail.size();
    }
};
```

## C++ · 原地维护各个序列长度对应的最小尾值

从左到右读入元素，在已整理的前缀上二分查找首个不小于它的尾值并覆盖。写指针永远不会越过当前读取下标，尚未处理的元素不受影响。相同值不会扩展严格递增序列。时间 O(n log n)，辅助空间 O(1)，会改写原数组。

### C++ · 对照解

```cpp
class Solution {
public:
    int lengthOfLIS(vector<int>& nums) {
        int used = 0;
        for (int x : nums) {
            if (!used || x > nums[used - 1])
                nums[used++] = x;
            else
                *lower_bound(nums.begin(), nums.begin() + used, x) = x;
        }
        return used;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int lengthOfLIS(int[] nums) {
        int[] tail = new int[nums.length];
        int n = 0;
        for (int x : nums) {
            int lo = 0, hi = n;
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                if (tail[mid] < x)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            tail[lo] = x;
            if (lo == n)
                n++;
        }
        return n;
    }
}
```

## Java · 用已读前缀存储各长度的最小结尾

把长度为 k 的递增子序列的最小结尾保存在输入数组第 k−1 位。二分寻找首个不小于当前值的位置，写入处一定在已经读过的前缀中，尚未访问的元素保持原样。时间 O(n log(n+1))，辅助空间 O(1)。若需要保留原数组，可选基础解。

### Java · 对照解

```java
class Solution {
    public int lengthOfLIS(int[] nums) {
        int size = 0;
        for (int x : nums) {
            if (size == 0 || x > nums[size - 1])
                nums[size++] = x;
            else {
                int pos = Arrays.binarySearch(nums, 0, size, x);
                if (pos < 0) nums[-pos - 1] = x;
            }
        }
        return size;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,279 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 300` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
