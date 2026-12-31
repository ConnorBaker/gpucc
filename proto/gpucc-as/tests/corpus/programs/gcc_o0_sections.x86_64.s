	.file	"rich.c"
	.text
	.section	.data.table,"aw"
	.align 32
	.type	table, @object
	.size	table, 128
table:
	.quad	1
	.quad	2
	.quad	3
	.quad	5
	.quad	8
	.quad	13
	.zero	80
	.section	.rodata
.LC0:
	.string	"zero"
.LC1:
	.string	"one"
.LC2:
	.string	"two"
.LC3:
	.string	"three"
	.section	.data.rel.ro.local.names,"aw"
	.align 32
	.type	names, @object
	.size	names, 32
names:
	.quad	.LC0
	.quad	.LC1
	.quad	.LC2
	.quad	.LC3
	.globl	global_value
	.section	.data.global_value,"aw"
	.align 4
	.type	global_value, @object
	.size	global_value, 4
global_value:
	.long	42
	.globl	global_array
	.section	.data.global_array,"aw"
	.align 32
	.type	global_array, @object
	.size	global_array, 32
global_array:
	.quad	-1
	.quad	2
	.quad	-3
	.quad	4
	.section	.bss.bss_counter,"aw",@nobits
	.align 4
	.type	bss_counter, @object
	.size	bss_counter, 4
bss_counter:
	.zero	4
	.globl	big_buffer
	.section	.bss.big_buffer,"aw",@nobits
	.align 32
	.type	big_buffer, @object
	.size	big_buffer, 4096
big_buffer:
	.zero	4096
	.globl	tls_value
	.section	.tdata.tls_value,"awT",@progbits
	.align 4
	.type	tls_value, @object
	.size	tls_value, 4
tls_value:
	.long	7
	.globl	tls_zero
	.section	.tbss.tls_zero,"awT",@nobits
	.align 8
	.type	tls_zero, @object
	.size	tls_zero, 8
tls_zero:
	.zero	8
	.section	.tdata.tls_static,"awT",@progbits
	.align 4
	.type	tls_static, @object
	.size	tls_static, 4
tls_static:
	.long	3
	.section	.text.weak_hook,"ax",@progbits
	.weak	weak_hook
	.type	weak_hook, @function
weak_hook:
.LFB0:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movl	%edi, -4(%rbp)
	movl	-4(%rbp), %eax
	addl	$1, %eax
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE0:
	.size	weak_hook, .-weak_hook
	.section	.text.hidden_helper,"ax",@progbits
	.globl	hidden_helper
	.hidden	hidden_helper
	.type	hidden_helper, @function
hidden_helper:
.LFB1:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movl	%edi, -4(%rbp)
	movl	-4(%rbp), %edx
	movl	%edx, %eax
	addl	%eax, %eax
	addl	%edx, %eax
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE1:
	.size	hidden_helper, .-hidden_helper
	.section	.text.mix,"ax",@progbits
	.type	mix, @function
mix:
.LFB2:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movq	%rdi, -8(%rbp)
	movq	%rsi, -16(%rbp)
	movq	-16(%rbp), %rax
	shrq	$7, %rax
	xorq	%rax, -8(%rbp)
	movq	-8(%rbp), %rax
	movabsq	$-7046029254386353131, %rdx
	imulq	%rdx, %rax
	movq	%rax, -8(%rbp)
	movq	-8(%rbp), %rax
	salq	$13, %rax
	xorq	%rax, -8(%rbp)
	movq	-16(%rbp), %rcx
	movabsq	$896011011859258473, %rdx
	movq	%rcx, %rax
	mulq	%rdx
	movq	%rcx, %rax
	subq	%rdx, %rax
	shrq	%rax
	addq	%rdx, %rax
	shrq	$19, %rax
	imulq	$1000003, %rax, %rdx
	movq	%rcx, %rax
	subq	%rdx, %rax
	movq	-8(%rbp), %rdx
	addq	%rdx, %rax
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE2:
	.size	mix, .-mix
	.section	.text.atomic_add,"ax",@progbits
	.globl	atomic_add
	.type	atomic_add, @function
atomic_add:
.LFB3:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movq	%rdi, -8(%rbp)
	movq	%rsi, -16(%rbp)
	movq	-8(%rbp), %rax
	movq	-16(%rbp), %rdx
	lock xaddq	%rdx, (%rax)
	movq	%rdx, %rax
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE3:
	.size	atomic_add, .-atomic_add
	.section	.text.atomic_xchg,"ax",@progbits
	.globl	atomic_xchg
	.type	atomic_xchg, @function
atomic_xchg:
.LFB4:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movq	%rdi, -8(%rbp)
	movl	%esi, -12(%rbp)
	movq	-8(%rbp), %rax
	movl	-12(%rbp), %edx
	xchgl	(%rax), %edx
	movl	%edx, %eax
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE4:
	.size	atomic_xchg, .-atomic_xchg
	.section	.text.atomic_cas,"ax",@progbits
	.globl	atomic_cas
	.type	atomic_cas, @function
atomic_cas:
.LFB5:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movq	%rdi, -8(%rbp)
	movq	%rsi, -16(%rbp)
	movq	%rdx, -24(%rbp)
	movq	-8(%rbp), %rdx
	movq	-16(%rbp), %rax
	movq	(%rax), %rax
	movq	-24(%rbp), %rcx
	lock cmpxchgq	%rcx, (%rdx)
	movq	%rax, %rcx
	sete	%al
	testb	%al, %al
	jne	.L12
	movq	-16(%rbp), %rdx
	movq	%rcx, (%rdx)
.L12:
	movzbl	%al, %eax
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE5:
	.size	atomic_cas, .-atomic_cas
	.section	.text.atomic_or8,"ax",@progbits
	.globl	atomic_or8
	.type	atomic_or8, @function
atomic_or8:
.LFB6:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movq	%rdi, -8(%rbp)
	movb	%sil, -9(%rbp)
	movq	-8(%rbp), %rdx
	movzbl	(%rdx), %eax
.L15:
	movl	%eax, %esi
	movl	%eax, %ecx
	orb	-9(%rbp), %cl
	lock cmpxchgb	%cl, (%rdx)
	sete	%cl
	testb	%cl, %cl
	je	.L15
	movl	%esi, %eax
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE6:
	.size	atomic_or8, .-atomic_or8
	.section	.text.atomic_and16,"ax",@progbits
	.globl	atomic_and16
	.type	atomic_and16, @function
atomic_and16:
.LFB7:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movq	%rdi, -8(%rbp)
	movw	%si, -10(%rbp)
	movq	-8(%rbp), %rdx
	movzwl	(%rdx), %eax
.L18:
	movl	%eax, %ecx
	andw	-10(%rbp), %cx
	movl	%ecx, %esi
	lock cmpxchgw	%cx, (%rdx)
	sete	%cl
	testb	%cl, %cl
	je	.L18
	movl	%esi, %eax
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE7:
	.size	atomic_and16, .-atomic_and16
	.section	.text.atomic_store,"ax",@progbits
	.globl	atomic_store
	.type	atomic_store, @function
atomic_store:
.LFB8:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movq	%rdi, -8(%rbp)
	movq	%rsi, -16(%rbp)
	movq	-16(%rbp), %rdx
	movq	-8(%rbp), %rax
	xchgq	(%rax), %rdx
	nop
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE8:
	.size	atomic_store, .-atomic_store
	.section	.text.atomic_load,"ax",@progbits
	.globl	atomic_load
	.type	atomic_load, @function
atomic_load:
.LFB9:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movq	%rdi, -8(%rbp)
	movq	-8(%rbp), %rax
	movq	(%rax), %rax
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE9:
	.size	atomic_load, .-atomic_load
	.section	.text.barrier,"ax",@progbits
	.globl	barrier
	.type	barrier, @function
barrier:
.LFB10:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	lock orq	$0, (%rsp)
	nop
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE10:
	.size	barrier, .-barrier
	.section	.text.classify,"ax",@progbits
	.globl	classify
	.type	classify, @function
classify:
.LFB11:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	subq	$16, %rsp
	movl	%edi, -4(%rbp)
	cmpl	$9, -4(%rbp)
	je	.L25
	cmpl	$9, -4(%rbp)
	jg	.L26
	cmpl	$7, -4(%rbp)
	je	.L27
	cmpl	$7, -4(%rbp)
	jg	.L26
	cmpl	$6, -4(%rbp)
	je	.L28
	cmpl	$6, -4(%rbp)
	jg	.L26
	cmpl	$5, -4(%rbp)
	je	.L29
	cmpl	$5, -4(%rbp)
	jg	.L26
	cmpl	$4, -4(%rbp)
	je	.L30
	cmpl	$4, -4(%rbp)
	jg	.L26
	cmpl	$3, -4(%rbp)
	je	.L31
	cmpl	$3, -4(%rbp)
	jg	.L26
	cmpl	$2, -4(%rbp)
	je	.L32
	cmpl	$2, -4(%rbp)
	jg	.L26
	cmpl	$0, -4(%rbp)
	je	.L33
	cmpl	$1, -4(%rbp)
	je	.L34
	jmp	.L26
.L33:
	movl	$10, %eax
	jmp	.L35
.L34:
	movl	-4(%rbp), %eax
	movl	%eax, %edi
	call	external_fn@PLT
	jmp	.L35
.L32:
	movl	bss_counter(%rip), %eax
	leal	1(%rax), %edx
	movl	%edx, bss_counter(%rip)
	jmp	.L35
.L31:
	movl	global_value(%rip), %edx
	movl	%edx, %eax
	sall	$3, %eax
	subl	%edx, %eax
	jmp	.L35
.L30:
	movl	-4(%rbp), %eax
	andl	$15, %eax
	cltq
	leaq	0(,%rax,8), %rdx
	leaq	table(%rip), %rax
	movq	(%rdx,%rax), %rax
	jmp	.L35
.L29:
	movl	%fs:tls_value@tpoff, %edx
	movl	%fs:tls_static@tpoff, %eax
	addl	%edx, %eax
	jmp	.L35
.L28:
	movl	-4(%rbp), %eax
	movl	%eax, %edi
	call	hidden_helper
	jmp	.L35
.L27:
	movl	-4(%rbp), %eax
	movl	%eax, %edi
	call	weak_hook
	jmp	.L35
.L25:
	movl	external_counter(%rip), %eax
	jmp	.L35
.L26:
	movl	$-1, %eax
.L35:
	leave
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE11:
	.size	classify, .-classify
	.section	.rodata
.LC4:
	.string	"many"
	.section	.text.name_of,"ax",@progbits
	.globl	name_of
	.type	name_of, @function
name_of:
.LFB12:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movl	%edi, -4(%rbp)
	cmpl	$3, -4(%rbp)
	setbe	%al
	movzbl	%al, %eax
	andl	$1, %eax
	testb	%al, %al
	je	.L37
	movl	-4(%rbp), %eax
	leaq	0(,%rax,8), %rdx
	leaq	names(%rip), %rax
	movq	(%rdx,%rax), %rax
	jmp	.L39
.L37:
	leaq	.LC4(%rip), %rax
.L39:
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE12:
	.size	name_of, .-name_of
	.section	.text.walk,"ax",@progbits
	.globl	walk
	.type	walk, @function
walk:
.LFB13:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	subq	$16, %rsp
	movq	%rdi, -8(%rbp)
	movq	%rsi, -16(%rbp)
	jmp	.L41
.L45:
	movq	-8(%rbp), %rax
	movl	16(%rax), %eax
	andl	$128, %eax
	testl	%eax, %eax
	je	.L42
	movq	-8(%rbp), %rax
	movq	8(%rax), %rdx
	movq	-16(%rbp), %rax
	movq	%rdx, %rsi
	movq	%rax, %rdi
	call	mix
	movq	%rax, -16(%rbp)
	jmp	.L43
.L42:
	movq	-8(%rbp), %rax
	movzbl	20(%rax), %eax
	cmpb	$120, %al
	jne	.L44
	movq	-8(%rbp), %rax
	movzbl	24(%rax), %eax
	movsbq	%al, %rax
	addq	%rax, -16(%rbp)
	jmp	.L43
.L44:
	movq	-8(%rbp), %rax
	movq	8(%rax), %rax
	sarq	$3, %rax
	subq	%rax, -16(%rbp)
.L43:
	movq	-8(%rbp), %rax
	movq	(%rax), %rax
	movq	%rax, -8(%rbp)
.L41:
	cmpq	$0, -8(%rbp)
	jne	.L45
	movq	-16(%rbp), %rax
	leave
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE13:
	.size	walk, .-walk
	.section	.text.sum_array,"ax",@progbits
	.globl	sum_array
	.type	sum_array, @function
sum_array:
.LFB14:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movq	%rdi, -24(%rbp)
	movq	%rsi, -32(%rbp)
	movq	$0, -8(%rbp)
	movq	$0, -16(%rbp)
	jmp	.L48
.L49:
	movq	-16(%rbp), %rax
	leaq	0(,%rax,8), %rdx
	movq	-24(%rbp), %rax
	addq	%rdx, %rax
	movq	(%rax), %rax
	movq	-16(%rbp), %rdx
	addq	$1, %rdx
	imulq	%rdx, %rax
	addq	%rax, -8(%rbp)
	addq	$1, -16(%rbp)
.L48:
	movq	-16(%rbp), %rax
	cmpq	-32(%rbp), %rax
	jb	.L49
	movq	16+global_array(%rip), %rdx
	movq	-8(%rbp), %rax
	addq	%rdx, %rax
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE14:
	.size	sum_array, .-sum_array
	.section	.text.divmod,"ax",@progbits
	.globl	divmod
	.type	divmod, @function
divmod:
.LFB15:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	pushq	%rbx
	.cfi_offset 3, -24
	movq	%rdi, -24(%rbp)
	movq	%rsi, -32(%rbp)
	movl	%edx, -36(%rbp)
	movl	%ecx, -40(%rbp)
	movq	-24(%rbp), %rax
	cqto
	idivq	-32(%rbp)
	movq	%rax, %rcx
	movq	-24(%rbp), %rax
	cqto
	idivq	-32(%rbp)
	movq	%rdx, %rax
	addq	%rax, %rcx
	movl	-36(%rbp), %eax
	movl	$0, %edx
	divl	-40(%rbp)
	movl	%eax, %eax
	addq	%rax, %rcx
	movl	-36(%rbp), %eax
	movl	$0, %edx
	divl	-40(%rbp)
	movl	%edx, %eax
	movl	%eax, %eax
	subq	%rax, %rcx
	movq	%rcx, %r8
	movq	-24(%rbp), %rax
	cqto
	movq	-32(%rbp), %rcx
	movq	%rcx, %rcx
	movl	$0, %ebx
	movq	%rdx, %rdi
	imulq	%rcx, %rdi
	movq	%rbx, %rsi
	imulq	%rax, %rsi
	addq	%rdi, %rsi
	mulq	%rcx
	leaq	(%rsi,%rdx), %rcx
	movq	%rcx, %rdx
	movq	%rdx, %rax
	xorl	%edx, %edx
	addq	%r8, %rax
	movq	-8(%rbp), %rbx
	leave
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE15:
	.size	divmod, .-divmod
	.section	.text.bits,"ax",@progbits
	.globl	bits
	.type	bits, @function
bits:
.LFB16:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movq	%rdi, -8(%rbp)
	movl	%esi, -12(%rbp)
	movl	-12(%rbp), %eax
	andl	$63, %eax
	movq	-8(%rbp), %rdx
	movl	%eax, %ecx
	shrq	%cl, %rdx
	movq	%rdx, %rax
	movl	%eax, %esi
	movl	-12(%rbp), %eax
	negl	%eax
	andl	$63, %eax
	movq	-8(%rbp), %rdx
	movl	%eax, %ecx
	salq	%cl, %rdx
	movq	%rdx, %rax
	orl	%eax, %esi
	movl	%esi, %edx
	movq	-8(%rbp), %rax
	bswap	%eax
	xorl	%eax, %edx
	movq	-8(%rbp), %rax
	orq	$1, %rax
	bsrq	%rax, %rax
	xorq	$63, %rax
	xorl	%eax, %edx
	movq	-8(%rbp), %rax
	orq	$1, %rax
	rep bsfq	%rax, %rax
	xorl	%edx, %eax
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE16:
	.size	bits, .-bits
	.section	.text.select_min,"ax",@progbits
	.globl	select_min
	.type	select_min, @function
select_min:
.LFB17:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movl	%edi, -20(%rbp)
	movl	%esi, -24(%rbp)
	movl	%edx, -28(%rbp)
	movl	-24(%rbp), %edx
	movl	-20(%rbp), %eax
	cmpl	%eax, %edx
	cmovle	%edx, %eax
	movl	%eax, -4(%rbp)
	movl	-28(%rbp), %edx
	movl	-4(%rbp), %eax
	cmpl	%eax, %edx
	cmovle	%edx, %eax
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE17:
	.size	select_min, .-select_min
	.section	.text.is_between,"ax",@progbits
	.globl	is_between
	.type	is_between, @function
is_between:
.LFB18:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movl	%edi, -4(%rbp)
	movl	%esi, -8(%rbp)
	movl	%edx, -12(%rbp)
	movl	-4(%rbp), %eax
	cmpl	-8(%rbp), %eax
	jb	.L58
	movl	-4(%rbp), %eax
	cmpl	%eax, -12(%rbp)
	jb	.L58
	movl	$1, %eax
	jmp	.L59
.L58:
	movl	$0, %eax
.L59:
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE18:
	.size	is_between, .-is_between
	.section	.text.fill,"ax",@progbits
	.globl	fill
	.type	fill, @function
fill:
.LFB19:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movq	%rdi, -24(%rbp)
	movb	%sil, -25(%rbp)
	movq	%rdx, -40(%rbp)
	movq	$0, -8(%rbp)
	jmp	.L62
.L63:
	movq	-24(%rbp), %rdx
	movq	-8(%rbp), %rax
	addq	%rax, %rdx
	movzbl	-25(%rbp), %eax
	movb	%al, (%rdx)
	addq	$1, -8(%rbp)
.L62:
	movq	-8(%rbp), %rax
	cmpq	-40(%rbp), %rax
	jb	.L63
	nop
	nop
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE19:
	.size	fill, .-fill
	.section	.text.copy_big,"ax",@progbits
	.globl	copy_big
	.type	copy_big, @function
copy_big:
.LFB20:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	subq	$16, %rsp
	movq	%rdi, -8(%rbp)
	movq	-8(%rbp), %rdx
	leaq	big_buffer(%rip), %rax
	movq	%rdx, %rcx
	movl	$4096, %edx
	movq	%rcx, %rsi
	movq	%rax, %rdi
	call	memcpy@PLT
	movq	%fs:tls_zero@tpoff, %rax
	addq	$1, %rax
	movq	%rax, %fs:tls_zero@tpoff
	nop
	leave
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE20:
	.size	copy_big, .-copy_big
	.section	.rodata
.LC5:
	.string	"%s: %ld (%d args) %s\n"
	.section	.text.report,"ax",@progbits
	.globl	report
	.type	report, @function
report:
.LFB21:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	subq	$112, %rsp
	movq	%rdi, -104(%rbp)
	movl	%esi, -108(%rbp)
	movq	%rdx, -32(%rbp)
	movq	%rcx, -24(%rbp)
	movq	%r8, -16(%rbp)
	movq	%r9, -8(%rbp)
	movl	$16, -88(%rbp)
	leaq	16(%rbp), %rax
	movq	%rax, -80(%rbp)
	leaq	-48(%rbp), %rax
	movq	%rax, -72(%rbp)
	movq	$0, -56(%rbp)
	movl	$0, -60(%rbp)
	jmp	.L66
.L69:
	movl	-88(%rbp), %eax
	cmpl	$47, %eax
	ja	.L67
	movq	-72(%rbp), %rax
	movl	-88(%rbp), %edx
	movl	%edx, %edx
	addq	%rdx, %rax
	movl	-88(%rbp), %edx
	addl	$8, %edx
	movl	%edx, -88(%rbp)
	jmp	.L68
.L67:
	movq	-80(%rbp), %rax
	leaq	8(%rax), %rdx
	movq	%rdx, -80(%rbp)
.L68:
	movq	(%rax), %rax
	addq	%rax, -56(%rbp)
	addl	$1, -60(%rbp)
.L66:
	movl	-60(%rbp), %eax
	cmpl	-108(%rbp), %eax
	jl	.L69
	movl	-108(%rbp), %eax
	movl	%eax, %edi
	call	name_of
	movq	%rax, %rsi
	movl	-108(%rbp), %ecx
	movq	-56(%rbp), %rdx
	movq	-104(%rbp), %rax
	leaq	.LC5(%rip), %rdi
	movq	%rsi, %r8
	movq	%rax, %rsi
	movl	$0, %eax
	call	printf@PLT
	leave
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE21:
	.size	report, .-report
	.section	.text.apply,"ax",@progbits
	.globl	apply
	.type	apply, @function
apply:
.LFB22:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	subq	$16, %rsp
	movq	%rdi, -8(%rbp)
	movl	%esi, -12(%rbp)
	cmpq	$0, -8(%rbp)
	je	.L72
	movl	-12(%rbp), %eax
	movq	-8(%rbp), %rdx
	movl	%eax, %edi
	call	*%rdx
	jmp	.L74
.L72:
	movl	-12(%rbp), %eax
	movl	%eax, %edi
	call	weak_hook
.L74:
	leave
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE22:
	.size	apply, .-apply
	.section	.text.tail,"ax",@progbits
	.globl	tail
	.type	tail, @function
tail:
.LFB23:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	subq	$16, %rsp
	movl	%edi, -4(%rbp)
	movl	-4(%rbp), %eax
	addl	$1, %eax
	movl	%eax, %edi
	call	external_fn@PLT
	leave
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE23:
	.size	tail, .-tail
	.section	.text.init,"ax",@progbits
	.type	init, @function
init:
.LFB24:
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	movl	$5, bss_counter(%rip)
	leaq	global_value(%rip), %rax
	movq	%rax, 56+table(%rip)
	nop
	popq	%rbp
	.cfi_def_cfa 7, 8
	ret
	.cfi_endproc
.LFE24:
	.size	init, .-init
	.section	.init_array,"aw"
	.align 8
	.quad	init
	.ident	"GCC: (GNU) 16.2.0"
	.section	.note.GNU-stack,"",@progbits
