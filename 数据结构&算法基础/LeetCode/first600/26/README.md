# 26. 删除有序数组中的重复项

简单 · 算法 · [原题](https://leetcode.cn/problems/remove-duplicates-from-sorted-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../25/README.md) · [下一题](../27/README.md)

原地压缩有序数组，让每个数只保留一次，返回有效前缀长度。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/remove-duplicates-from-sorted-array/submissions/764033526/) | 362/362 | 1 ms | 63.32% | 20 MB | 98.97% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/remove-duplicates-from-sorted-array/submissions/764158437/) | 362/362 | 1 ms | 63.64% | 20.4 MB | 27.70% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 与已写入的最后一个值比较

写指针指向下一个可写位置。读取新值时，若前缀为空或新值与已写入的最后一个值不同，就把它追加到前缀。

### 为什么成立

数组已经有序，相同值必然连续。每次只在进入新的一段时写入一次，写指针不会超过尚未读取的位置。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

题目只检查前 k 项和返回的 k，无需删除后面未使用的元素。

### Python 3 · 基础解

```python
class Solution:
    def removeDuplicates(self, nums: list[int]) -> int:
        write = 0
        for x in nums:
            if not write or x != nums[write - 1]:
                nums[write] = x
                write += 1
        return write
```

## 缓存上一种值，避免反复读已写前缀

把最近写下的值保存在局部变量中。遇到新的数才向前缀末尾写入，并同步更新这个变量。

有序数组中同一值只构成一段，只有段首才会触发写入。写指针不会越过当前读取位置，因此尚未访问的数据保持完好。

时间为 O(n)，辅助空间为 O(1)。空数组返回零。整段值都相同时只保留初始元素。

### Python 3 · 对照解

```python
class Solution:
    def removeDuplicates(self, nums):
        if not nums:
            return 0
        last = nums[0]
        end = 1
        for x in nums:
            if x != last:
                last = x
                nums[end] = x
                end += 1
        return end
```

## C++ 与 Java 的实现细节

有序输入中相同值连续出现，只在新值与最后写入值不同时扩展有效前缀。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int removeDuplicates(vector<int>& nums) {
        int size = 0;
        for (int x : nums)
            if (size == 0 || nums[size - 1] != x) nums[size++] = x;
        return size;
    }
};
```

### Java

```java
class Solution {
    public int removeDuplicates(int[] nums) {
        int size = 0;
        for (int x : nums)
            if (size == 0 || nums[size - 1] != x)
                nums[size++] = x;
        return size;
    }
}
```

## 本地复核

基础解 通过 2 + 100 组、对照解 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
