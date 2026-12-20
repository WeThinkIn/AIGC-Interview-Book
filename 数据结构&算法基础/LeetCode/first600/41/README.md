# 41. 缺失的第一个正数

困难 · 算法 · [原题](https://leetcode.cn/problems/first-missing-positive/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../40/README.md) · [下一题](../42/README.md)

在无序整数数组中找最小的缺失正数，要求线性时间和常数额外空间。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764027576/) | 183/183 | 63 ms | 44.44% | 31.8 MB | 38.25% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764031971/) | 183/183 | 59 ms | 50.15% | 31.9 MB | 26.22% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764168809/) | 183/183 | 3 ms | 52.50% | 72.9 MB | 31.13% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764168858/) | 183/183 | 2 ms | 58.24% | 84.1 MB | 27.96% |

</div>

## 把有效正数放回对应下标

长度为 n 时答案至多为 n+1。把 1 到 n 内的数 x 放到下标 x−1。若目标位置已经有 x，直接停下。最后按序检查第一个错位位置。

### 为什么成立

每次交换至少使一个有效值永久归位。后续交换不会把已归位的值挤掉，因此总交换次数不超过 n。若所有位置都正确，只剩 n+1 可选。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

出现重复值时若没有目标位置判重，两个相同元素会无限交换。主实现会重排原数组。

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

## C++ 与 Java 的实现细节

把区间内的每个正数放到值减一的位置，目的地已有相同值时停止，避免重复元素死循环。每次交换至少安置一个数，时间 O(n)，空间 O(1)。

### C++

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

### Java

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

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 46 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
